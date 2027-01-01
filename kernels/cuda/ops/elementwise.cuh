// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The kernel of the elementwise functions of MF-A tensors on the device: one
// chain per element with one rounding into MF16-A at its end. The results are
// those of the scalar reference (kernels/reference), bit for bit, for a given
// output scale 2^ko. A function is a Chain (below); SiLU and SwiGLU are the
// chain of ops/swiglu.cuh, softmax and RMSNorm those of ops/reduce.cuh.
//
// A thread takes 8 consecutive elements of a row (one 16-byte load of MF16-A
// codes, 8 bytes of MF8-A); the four threads of a block of 32 find the largest
// scale byte of their elements by two shuffles, and write their 8 codes with
// one 16-byte store. The byte is monotone in the magnitude of a result, so the
// maximum of the bytes of the elements is the byte of the largest one.
//
// The format is read and written in packed words. The codes of a word (two of
// MF16, four of MF8) share one lattice step (the knee) and one sign test, done
// on the word at once; the lattice integer times the multiplier mu of the
// block is one 16-bit multiply per element. The result of the chain is
// rounded under the byte of its block, which is the same for all 32 elements:
// the codes of a byte below 127 take one division per element (FastNode), a
// block whose byte is 127 saturates and takes the general rounding. The signs
// of the codes are applied to the words of the output, two at a time.
#ifndef MF_KERNELS_CUDA_OPS_ELEMENTWISE_CUH_
#define MF_KERNELS_CUDA_OPS_ELEMENTWISE_CUH_

#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "kernels/cuda/math/functions.cuh"
#include "kernels/cuda/math/round.cuh"
#include "kernels/cuda/math/swiglu.cuh"
#include "kernels/cuda/ops/launch.hpp"

namespace mf::cuda::kernels {

// The threads of a block.
constexpr int kElementwiseThreads = 256;

// What a probe build of the kernel removes (helpers/cuda, probe.cuh): nothing;
// the loads from global memory, which return a hash of their address; the
// arithmetic, replaced by one xor of the operands, so that the loads and the
// stores are not dead code.
constexpr int kElementwiseNone = 0, kElementwiseNoMemory = 1,
              kElementwiseNoCompute = 2;

// The rows of a grid: a block loops over the rows y, y + gridDim.y, so the
// tables it loads serve many rows.
constexpr size_t kElementwiseGridRows = 256;

// Returns the grid for tensors of rows x cols: a block of threads covers the
// groups of 8 elements of one row, and the rows go along y.
inline dim3 ElementwiseGrid(size_t rows, size_t cols) {
  const size_t groups = cols / 8;
  return {static_cast<unsigned>((groups + kElementwiseThreads - 1) /
                                kElementwiseThreads),
          static_cast<unsigned>(
              rows < kElementwiseGridRows ? rows : kElementwiseGridRows)};
}

// ---------------------------------------------------------------- the format

// Returns the bytes of `x` selected by `kSelector` (a nibble per result byte:
// 0 .. 7 a byte of x, 8 .. 15 the sign of that byte replicated).
template <uint32_t kSelector>
MF_DEVICE uint32_t Permuted(uint32_t x) {
  uint32_t result;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(result) : "r"(x), "n"(kSelector));
  return result;
}

// Loads the words of the codes of the group `group` of a row of `kBits`-bit
// codes: 4 words of two MF16 codes, or 2 words of four MF8 codes.
template <int kBits, int kProbe>
MF_DEVICE void LoadWords(const uint8_t* row_codes, size_t group,
                         uint32_t (&words)[kBits == 16 ? 4 : 2]) {
  if constexpr (kBits == 16) {
    uint4 raw;
    if constexpr (kProbe == kElementwiseNoMemory) {
      const uint8_t* p = row_codes + group * 16;
      raw = make_uint4(ProbeWord(p, 0), ProbeWord(p, 1), ProbeWord(p, 2),
                       ProbeWord(p, 3));
    } else {
      raw = *reinterpret_cast<const uint4*>(row_codes + group * 16);
    }
    words[0] = raw.x;
    words[1] = raw.y;
    words[2] = raw.z;
    words[3] = raw.w;
  } else {
    uint2 raw;
    if constexpr (kProbe == kElementwiseNoMemory) {
      const uint8_t* p = row_codes + group * 8;
      raw = make_uint2(ProbeWord(p, 0), ProbeWord(p, 1));
    } else {
      raw = *reinterpret_cast<const uint2*>(row_codes + group * 8);
    }
    words[0] = raw.x;
    words[1] = raw.y;
  }
}

// Loads the scale byte at `p`.
template <int kProbe>
MF_DEVICE uint32_t LoadScale(const uint8_t* p) {
  if constexpr (kProbe == kElementwiseNoMemory) {
    return (ProbeWord(p, 0) >> 24) & 127u;
  } else {
    return *p;
  }
}

// Returns the lattice integers K (m + max(0, m - knee), m the magnitude of a
// code) of the codes of a word, in the lanes of the word. The excess over the
// knee is taken where m + (2^(w-1) - knee) reaches 2^(w-1): that bit, copied
// over its lane, masks the lanes below the knee. The lanes do not carry into
// each other (K stays below 2^w).
template <int kBits>
MF_DEVICE uint32_t LatticeWord(uint32_t word) {
  if constexpr (kBits == 16) {
    constexpr uint32_t kLane = 0x7FFF7FFFu;
    constexpr uint32_t kOffset = (0x8000u - kMf16Knee) * 0x00010001u;
    const uint32_t m = word & kLane;
    const uint32_t reached = m + kOffset;
    return m + (reached & Permuted<0xBB99u>(reached) & kLane);
  } else {
    constexpr uint32_t kLane = 0x7F7F7F7Fu;
    constexpr uint32_t kOffset = (0x80u - 72u) * 0x01010101u;
    const uint32_t m = word & kLane;
    const uint32_t reached = m + kOffset;
    return m + (reached & Permuted<0xBA98u>(reached) & kLane);
  }
}

// The lattice words of a group of codes.
template <int kBits>
struct Lattice {
  uint32_t words[kBits == 16 ? 4 : 2];

  // Reads the lattice integers of the words `raw`.
  MF_DEVICE explicit Lattice(const uint32_t (&raw)[kBits == 16 ? 4 : 2]) {
    MF_UNROLL
    for (int i = 0; i < (kBits == 16 ? 4 : 2); ++i) {
      words[i] = LatticeWord<kBits>(raw[i]);
    }
  }

  // Returns K of element `i`.
  MF_DEVICE uint32_t Integer(int i) const {
    if constexpr (kBits == 16) {
      return (i & 1) != 0 ? words[i / 2] >> 16 : words[i / 2] & 0xFFFFu;
    } else {
      return __byte_perm(words[i / 4], 0, 0x4440 + (i & 3));
    }
  }

  // Returns K mu of element `i` (below 2^20): one multiply of 16 bits.
  MF_DEVICE uint32_t Magnitude(int i, uint32_t mu) const {
    if constexpr (kBits == 16) {
      return (i & 1) != 0 ? Product16High(words[i / 2], mu)
                          : Product16(words[i / 2], mu);
    } else {
      return Product16(Integer(i), mu);
    }
  }
};

// Returns whether the code `i` of the words `raw` has its sign bit set.
template <int kBits>
MF_DEVICE bool IsNegative(const uint32_t (&raw)[kBits == 16 ? 4 : 2], int i) {
  if constexpr (kBits == 16) {
    return ((raw[i / 2] >> (15 + 16 * (i & 1))) & 1u) != 0;
  } else {
    return ((raw[i / 4] >> (7 + 8 * (i & 3))) & 1u) != 0;
  }
}

// Returns the signs of the codes 2j and 2j + 1 in bits 15 and 31.
template <int kBits>
MF_DEVICE uint32_t PairSigns(const uint32_t (&raw)[kBits == 16 ? 4 : 2],
                             int j) {
  if constexpr (kBits == 16) {
    return raw[j] & 0x80008000u;
  } else {
    // The bytes 2 (j & 1) and 2 (j & 1) + 1 of the word move to the bytes 1
    // and 3.
    const uint32_t low = 2 * static_cast<uint32_t>(j & 1);
    const uint32_t selector = 0x0404u | (low << 4) | ((low + 1) << 12);
    return __byte_perm(raw[j / 2], 0u, selector) & 0x80008000u;
  }
}

// ---------------------------------------------------------------- the chains

// An element of an operand as the chains read it: V = K mu and K apart, mu -
// 8, the sign bit of the code (also set for a negative zero) and the exponent
// x + kx - h of V.
struct Arg {
  uint32_t v, k, mu_index;
  int exponent;
  bool negative;
};

MF_DEVICE bool IsBelowZero(const Arg& x) { return x.negative && x.k != 0; }

// What a chain is: Tables, its tables in shared memory, loaded by Load; Params,
// its argument of the kernel; Row, what RowOf takes from them once for a row;
// Element, the number of an element (kNear as IsNear of the exponent of the
// block of x chooses it). kSignOfOperands: the sign of a result is the product
// of the signs of the codes, and the number has none.
struct NoParams {};
struct NoRow {};
struct PlainChain {
  using Params = NoParams;
  using Row = NoRow;
  static constexpr bool kSignOfOperands = false;
  static constexpr int kBlocksPerSm = 3;
  template <class Tables>
  MF_DEVICE static Row RowOf(const Params& /*unused*/, size_t /*unused*/,
                             const Tables& /*unused*/) {
    return {};
  }
  MF_DEVICE static bool IsNear(int /*unused*/) { return true; }
};

struct ExpTables : PlainChain {
  using Tables = ChainTables;
  MF_DEVICE static void Load(Tables& t) { LoadChainTables(t); }
};

// The functions of one tensor, and pow and divide of two.
template <Function kFunction>
struct FunctionChain;

template <>
struct FunctionChain<Function::kSigmoid> : ExpTables {
  MF_DEVICE static bool IsNear(int exponent) {
    return IsNearExponent(exponent);
  }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& /*unused*/) {
    const bool negative = x.negative;
    if (x.k == 0) return Num{0x80000000u, -32, false};
    if constexpr (kNear) {
      uint32_t fraction;
      const Num u = ExpOfNegativeNear(x.v, x.exponent, t, &fraction);
      const Num r = ReciprocalOf(fraction, t);
      return negative ? Multiplied(u, r) : r;
    } else {
      return Sigmoid(x.v, x.exponent, negative, t);
    }
  }
};

template <>
struct FunctionChain<Function::kTanh> : ExpTables {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& /*unused*/) {
    return x.k == 0 ? Zero() : Tanh(x.v, x.exponent, x.negative, t);
  }
};

template <>
struct FunctionChain<Function::kGelu> : ExpTables {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& /*unused*/) {
    return x.k == 0 ? Zero() : Gelu(x.v, x.exponent, x.negative, t);
  }
};

template <>
struct FunctionChain<Function::kExp2> : ExpTables {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    return PowerOfTwo(Pair32{0, x.v}, x.exponent, IsBelowZero(x), t, flags);
  }
};

template <>
struct FunctionChain<Function::kExp> : ExpTables {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    return Exp(x.v, x.exponent, IsBelowZero(x), t, flags);
  }
};

template <>
struct FunctionChain<Function::kLog2> : PlainChain {
  using Tables = LogTables;
  MF_DEVICE static void Load(Tables& t) { LoadLogTables(t); }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    if (x.k == 0) {
      flags |= kChainSaturated;
      return Largest(true);
    }
    if (x.negative) {
      flags |= kChainInvalid;
      return Zero();
    }
    return Log2(x.k, x.mu_index, x.exponent, t);
  }
};

template <>
struct FunctionChain<Function::kSqrt> : PlainChain {
  using Tables = RootTables;
  MF_DEVICE static void Load(Tables& t) { LoadRootTables(t); }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    if (x.k == 0) return Zero();
    if (x.negative) {
      flags |= kChainInvalid;
      return Zero();
    }
    return Sqrt(x.v, x.exponent, t);
  }
};

template <>
struct FunctionChain<Function::kRsqrt> : FunctionChain<Function::kSqrt> {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    if (x.k == 0) {
      flags |= kChainSaturated;
      return Largest(false);
    }
    if (x.negative) {
      flags |= kChainInvalid;
      return Zero();
    }
    return Rsqrt(x.v, x.exponent, true, t);
  }
};

template <>
struct FunctionChain<Function::kPow> : PlainChain {
  using Tables = PowTables;
  MF_DEVICE static void Load(Tables& t) {
    LoadLogTables(t.log);
    LoadChainTables(t.exp);
  }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& y,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    return Pow(x.k, IsBelowZero(x), x.mu_index, x.exponent, y.v, IsBelowZero(y),
               y.exponent, t, flags);
  }
};

template <>
struct FunctionChain<Function::kDivide> : ExpTables {
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& y,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& flags) {
    if (y.k == 0) {
      if (x.k == 0) {
        flags |= kChainInvalid;
        return Zero();
      }
      flags |= kChainSaturated;
      return Largest(x.negative);
    }
    if (x.k == 0) return Zero();
    return Quotient(x.v, x.exponent, y.v, y.exponent, x.negative != y.negative,
                    t);
  }
};

// ---------------------------------------------------------------- the kernel

// Computes out = Chain(a, b) for tensors of rows x cols (cols % 32 == 0) with
// the output scale 2^ko: the codes and the scale bytes of MF16-A. kBitsB = 0:
// no second operand (it reads as 1). With kPeak it writes no output and takes
// the exponent of the largest result into stats->peak_length. The grid is
// ElementwiseGrid.
template <class Chain, int kBitsA, int kBitsB, bool kPeak, int kProbe>
MF_DEVICE void ElementwiseBody(const Operand& a, const Operand& b, size_t rows,
                               size_t cols, int ko,
                               const typename Chain::Params& params,
                               uint8_t* out_codes, uint8_t* out_scales,
                               ActStrides out_strides, unsigned* flags,
                               CodecStats* stats) {
  __shared__ typename Chain::Tables tables;
  Chain::Load(tables);
  __syncthreads();
  const uint32_t groups = static_cast<uint32_t>(cols / 8);
  const uint32_t group = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = group < groups;
  // The rows of a block are y, y + gridDim.y, ...: the pointers of a row move
  // by the strides times gridDim.y.
  const size_t first = blockIdx.y, step = gridDim.y;
  const uint8_t* a_codes = a.codes + first * a.strides.code_bytes;
  const uint8_t* a_scales = a.scales + first * a.strides.scale_bytes;
  const uint8_t* b_codes = b.codes + first * b.strides.code_bytes;
  const uint8_t* b_scales = b.scales + first * b.strides.scale_bytes;
  uint8_t* row_codes = out_codes + first * out_strides.code_bytes;
  uint8_t* row_scales = out_scales + first * out_strides.scale_bytes;
  const size_t a_code_step = step * a.strides.code_bytes;
  const size_t a_scale_step = step * a.strides.scale_bytes;
  const size_t b_code_step = step * b.strides.code_bytes;
  const size_t b_scale_step = step * b.strides.scale_bytes;
  const size_t out_code_step = step * out_strides.code_bytes;
  const size_t out_scale_step = step * out_strides.scale_bytes;
  // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
  unsigned element_flags = 0;
  // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
  int peak = INT_MIN;
  for (size_t row = first; row < rows; row += step, a_codes += a_code_step,
              a_scales += a_scale_step, b_codes += b_code_step,
              b_scales += b_scale_step, row_codes += out_code_step,
              row_scales += out_scale_step) {
    Num results[8];
    // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
    uint32_t exponent_keys[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
    uint32_t block_exponent = 0, block_mantissa = 0;
    uint32_t a_raw[kBitsA == 16 ? 4 : 2];
    // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
    uint32_t b_raw[kBitsB == 16 ? 4 : 2] = {0, 0};
    if (valid) {
      const typename Chain::Row context = Chain::RowOf(params, row, tables);
      LoadWords<kBitsA, kProbe>(a_codes, group, a_raw);
      const uint32_t a_byte = LoadScale<kProbe>(a_scales + group / 4);
      // NOLINTNEXTLINE(misc-const-correctness): assigned in a branch
      uint32_t b_byte = 0;
      if constexpr (kBitsB != 0) {
        LoadWords<kBitsB, kProbe>(b_codes, group, b_raw);
        b_byte = LoadScale<kProbe>(b_scales + group / 4);
      }
      const uint32_t a_mu = 8 + (a_byte & 7);
      const int a_exponent = static_cast<int>((a_byte >> 3) & 15) + a.exponent;
      const uint32_t b_mu = 8 + (b_byte & 7);
      const int b_exponent =
          kBitsB != 0 ? static_cast<int>((b_byte >> 3) & 15) + b.exponent : 0;
      const Lattice<kBitsA> a_lattice(a_raw);
      const Lattice<(kBitsB == 0 ? 8 : kBitsB)> b_lattice(b_raw);
      const auto x = [&](int i) {
        return Arg{a_lattice.Magnitude(i, a_mu), a_lattice.Integer(i),
                   a_byte & 7, a_exponent, IsNegative<kBitsA>(a_raw, i)};
      };
      const auto y = [&](int i) {
        if constexpr (kBitsB == 0) {
          return Arg{1, 1, 0, 0, false};
        } else {
          return Arg{b_lattice.Magnitude(i, b_mu), b_lattice.Integer(i),
                     b_byte & 7, b_exponent, IsNegative<kBitsB>(b_raw, i)};
        }
      };
      // The exponent of the block takes one of two chains for all of its
      // elements.
      if constexpr (kProbe == kElementwiseNoCompute) {
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          results[i] = Num{
              x(i).v ^ y(i).v ^ static_cast<uint32_t>(a_exponent ^ b_exponent),
              0, false};
        }
      } else if (Chain::IsNear(a_exponent)) {
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          results[i] = Chain::template Element<true>(x(i), y(i), context,
                                                     tables, element_flags);
        }
      } else {
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          results[i] = Chain::template Element<false>(x(i), y(i), context,
                                                      tables, element_flags);
        }
      }
      if constexpr (kPeak) {
        // A number beyond the domain does not count (ChooseScale of the
        // reference).
        MF_UNROLL
        // NOLINTNEXTLINE(modernize-loop-convert): the unrolled loop of a kernel
        for (int i = 0; i < 8; ++i) {
          if (results[i].m != 0 && results[i].e < kSaturatedNum)
            peak = max(peak, results[i].e + 32);
        }
      } else {
        MF_UNROLL
        for (int i = 0; i < 8; ++i) exponent_keys[i] = ExponentKey(results[i]);
        block_exponent = max(max(max(exponent_keys[0], exponent_keys[1]),
                                 max(exponent_keys[2], exponent_keys[3])),
                             max(max(exponent_keys[4], exponent_keys[5]),
                                 max(exponent_keys[6], exponent_keys[7])));
      }
    }
    if constexpr (!kPeak) {
      // The four threads of a block of 32 share the largest number: the byte is
      // monotone in the magnitude, so it is the byte of the largest. Its
      // exponent key is the largest of the keys, and its mantissa the largest
      // among the numbers of that key: two reductions of one word each.
      block_exponent =
          max(block_exponent, __shfl_xor_sync(0xFFFFFFFFu, block_exponent, 1));
      block_exponent =
          max(block_exponent, __shfl_xor_sync(0xFFFFFFFFu, block_exponent, 2));
      if (valid) {
        uint32_t mantissas[8];
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          mantissas[i] = exponent_keys[i] == block_exponent ? results[i].m : 0u;
        }
        block_mantissa = max(max(max(mantissas[0], mantissas[1]),
                                 max(mantissas[2], mantissas[3])),
                             max(max(mantissas[4], mantissas[5]),
                                 max(mantissas[6], mantissas[7])));
      }
      block_mantissa =
          max(block_mantissa, __shfl_xor_sync(0xFFFFFFFFu, block_mantissa, 1));
      block_mantissa =
          max(block_mantissa, __shfl_xor_sync(0xFFFFFFFFu, block_mantissa, 2));
      if (!valid) continue;
      const uint32_t need = ScaleByteOfKey(block_exponent, block_mantissa, ko);
      uint32_t nodes[8];
      if (need != 127) {
        const uint32_t mu = 8u + (need & 7u);
        const uint32_t inverse = kInverseOfMu[need & 7u] << 7;
        const int base = static_cast<int>(need >> 3) + ko - 17;
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          if constexpr (kProbe == kElementwiseNoCompute) {
            nodes[i] = results[i].m & 0x7FFFu;
          } else {
            nodes[i] = FastNode(results[i].m, base - results[i].e, mu, inverse);
          }
        }
      } else {
        const BlockRounding rounding = RoundingOfByte(need);
        MF_UNROLL
        for (int i = 0; i < 8; ++i) {
          nodes[i] =
              CodeOfNum(results[i], results[i].e + 16 - ko, rounding) & 0x7FFFu;
        }
      }
      // The nodes of two elements in a word, and the signs on the nodes that
      // are not zero.
      uint32_t packed[4];
      MF_UNROLL
      for (int j = 0; j < 4; ++j) {
        // The offset stays far below 2^32: a 32-bit multiply is enough.
        // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
        const uint32_t pair = nodes[2 * j] | (nodes[2 * j + 1] << 16);
        // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
        uint32_t signs;
        if constexpr (Chain::kSignOfOperands) {
          signs = PairSigns<kBitsA>(a_raw, j);
          if constexpr (kBitsB != 0) signs ^= PairSigns<kBitsB>(b_raw, j);
        } else {
          // The offset stays far below 2^32: a 32-bit multiply is enough.
          // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
          signs = (results[2 * j].negative ? 0x8000u : 0u) |
                  (results[2 * j + 1].negative ? 0x80000000u : 0u);
          // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
        }
        packed[j] = pair | (signs & (pair + 0x7FFF7FFFu));
      }
      // The offset stays far below 2^32: a 32-bit multiply is enough.
      // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
      *reinterpret_cast<uint4*>(row_codes + group * 16) =
          make_uint4(packed[0], packed[1], packed[2], packed[3]);
      // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
      if ((group & 3) == 0) {
        row_scales[group / 4] = static_cast<uint8_t>(need);
      }
      if (group == 0) {
#pragma unroll 1
        for (size_t s = cols / 32; s < out_strides.scale_bytes; ++s) {
          row_scales[s] = 0;
        }
      }
    }
  }
  if (element_flags != 0 && flags != nullptr) atomicOr(flags, element_flags);
  if constexpr (kPeak) {
    // One atomic per warp; a warp of no results keeps the initial value.
    peak = WarpMax(peak);
    if ((threadIdx.x & 31) == 0) atomicMax(&stats->peak_length, peak);
  }
}

// The kernel of a function of one tensor.
template <Function kFunction, int kBits, bool kPeak,
          int kProbe = kElementwiseNone>
__global__ void __launch_bounds__(kElementwiseThreads,
                                  FunctionChain<kFunction>::kBlocksPerSm)
Elementwise(Operand a, size_t rows, size_t cols, int ko, uint8_t* out_codes,
            uint8_t* out_scales, ActStrides out_strides, unsigned* flags,
            CodecStats* stats) {
  ElementwiseBody<FunctionChain<kFunction>, kBits, 0, kPeak, kProbe>(
      a, Operand{}, rows, cols, ko, {}, out_codes, out_scales, out_strides,
      flags, stats);
}

// The kernel of a function of two tensors of one shape.
template <Function kFunction, int kBitsA, int kBitsB, bool kPeak,
          int kProbe = kElementwiseNone>
__global__ void __launch_bounds__(kElementwiseThreads,
                                  FunctionChain<kFunction>::kBlocksPerSm)
Pairwise(Operand a, Operand b, size_t rows, size_t cols, int ko,
         uint8_t* out_codes, uint8_t* out_scales, ActStrides out_strides,
         unsigned* flags, CodecStats* stats) {
  ElementwiseBody<FunctionChain<kFunction>, kBitsA, kBitsB, kPeak, kProbe>(
      a, b, rows, cols, ko, {}, out_codes, out_scales, out_strides, flags,
      stats);
}

template <Function kFunction, int kBits>
void RunElementwise(const FunctionCall& c) {
  const dim3 grid = ElementwiseGrid(c.rows, c.cols);
  if (c.stats != nullptr) {
    Elementwise<kFunction, kBits, true>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, c.rows, c.cols, c.ko, c.codes, c.scales, c.strides, c.flags,
            c.stats);
  } else {
    Elementwise<kFunction, kBits, false>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, c.rows, c.cols, c.ko, c.codes, c.scales, c.strides, c.flags,
            c.stats);
  }
}

template <Function kFunction, int kBitsA, int kBitsB>
void RunPairwise(const FunctionCall& c) {
  const dim3 grid = ElementwiseGrid(c.rows, c.cols);
  if (c.stats != nullptr) {
    Pairwise<kFunction, kBitsA, kBitsB, true>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, c.b, c.rows, c.cols, c.ko, c.codes, c.scales, c.strides,
            c.flags, c.stats);
  } else {
    Pairwise<kFunction, kBitsA, kBitsB, false>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, c.b, c.rows, c.cols, c.ko, c.codes, c.scales, c.strides,
            c.flags, c.stats);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_ELEMENTWISE_CUH_
