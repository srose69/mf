// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Softmax (e^(x - max) / the sum of the row) and RMSNorm (x gain / sqrt(mean
// of x^2 along the row + eps)) of MF-A tensors on the device, bit for bit as
// kernels/reference/activations.hpp.
//
// A row is reduced into three words of scratch by all the blocks of the grid
// (a warp adds its part with one atomic), so a long row takes as many threads
// as a batch of short ones; the result is then the elementwise kernel
// (ops/elementwise.cuh) with the numbers of the row as the context of its
// chain. The reductions are exact: the lattice integers of the largest element
// and of the differences, the sum of the exponentials in 40 fractional bits,
// the sum of the squares in three words.
//   softmax   the largest lattice integer; the sum of e^(x - max); the output.
//   RMSNorm   the sum of the squares; the output.
#ifndef MF_KERNELS_CUDA_OPS_REDUCE_CUH_
#define MF_KERNELS_CUDA_OPS_REDUCE_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/ops/elementwise.cuh"

namespace mf::cuda::kernels {

// The lattice integers of a row are signed and below 2^36 in magnitude; the
// largest is taken as an unsigned word above this bias, which zeroed scratch
// is below.
constexpr unsigned long long kLatticeBias = 1ull << 40;

// Returns the lattice integer (+/-) V 2^x of an element above the bias, x the
// exponent of its block.
MF_DEVICE unsigned long long BiasedLattice(const Arg& x, int base) {
  const unsigned long long m = static_cast<unsigned long long>(x.v)
                               << (x.exponent - base);
  return x.negative ? kLatticeBias - m : kLatticeBias + m;
}

// Returns e^(x - max) of an element, max the largest of the row.
MF_DEVICE Num SoftmaxTerm(const Arg& x, unsigned long long largest, int base,
                          const ChainTables& t) {
  const unsigned long long distance = largest - BiasedLattice(x, base);
  const uint32_t high = static_cast<uint32_t>(distance >> 32);
  const int cut = high == 0 ? 0 : Width(high);
  const uint32_t d = __funnelshift_r(static_cast<uint32_t>(distance), high,
                                     static_cast<uint32_t>(cut));
  return d == 0 ? One() : ExpOfNegative(d, base + cut, t);
}

// The passes over the rows of a tensor.
enum class Pass : uint8_t { kLargest = 0, kSum = 1, kSquares = 2 };

// The blocks of a grid of a pass take the groups of 8 elements of a row in
// turn; the rows go along y.
constexpr int kReduceThreads = 256;
constexpr uint32_t kReduceGroupsPerThread = 4;

inline dim3 ReduceGrid(size_t rows, size_t cols) {
  const size_t per_block = size_t(kReduceThreads) * kReduceGroupsPerThread;
  return {static_cast<unsigned>((cols / 8 + per_block - 1) / per_block),
          static_cast<unsigned>(
              rows < kElementwiseGridRows ? rows : kElementwiseGridRows)};
}

// Adds the words of the lanes of the warp.
MF_DEVICE unsigned long long SumOfWarp(unsigned long long v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

template <Pass kPass, int kBits>
__global__ void ReduceRows(Operand a, size_t rows, size_t cols,
                           unsigned long long* scratch) {
  __shared__ ChainTables tables;
  if constexpr (kPass == Pass::kSum) {
    LoadChainTables(tables);
    __syncthreads();
  }
  const uint32_t groups = static_cast<uint32_t>(cols / 8);
  const uint32_t stride = gridDim.x * blockDim.x;
  const int base = a.exponent;
  for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const uint8_t* codes = a.codes + row * a.strides.code_bytes;
    const uint8_t* scales = a.scales + row * a.strides.scale_bytes;
    unsigned long long* out = scratch + row * kReductionWords;
    const unsigned long long largest = kPass == Pass::kSum ? out[0] : 0;
    // NOLINTNEXTLINE(misc-const-correctness): summed by the pass
    unsigned long long value = 0;  // The largest, or the sum of a row.
    // NOLINTNEXTLINE(misc-const-correctness): summed by the pass
    uint32_t s0 = 0, s1 = 0, s2 = 0;  // The sum of the squares.
    for (uint32_t group = blockIdx.x * blockDim.x + threadIdx.x; group < groups;
         group += stride) {
      uint32_t raw[kBits == 16 ? 4 : 2];
      LoadWords<kBits, kElementwiseNone>(codes, group, raw);
      const uint32_t byte = scales[group / 4];
      const uint32_t mu = 8 + (byte & 7), x = (byte >> 3) & 15;
      const Lattice<kBits> lattice(raw);
      MF_UNROLL
      for (int i = 0; i < 8; ++i) {
        const Arg e{lattice.Magnitude(i, mu), 0, 0, static_cast<int>(x) + base,
                    IsNegative<kBits>(raw, i)};
        if constexpr (kPass == Pass::kLargest) {
          value = max(value, BiasedLattice(e, base));
        } else if constexpr (kPass == Pass::kSum) {
          // The term is at most 1: its integer of 40 fractional bits, cut.
          const Num term = SoftmaxTerm(e, largest, base, tables);
          const int shift = -(term.e + 8);
          if (shift < 64) {
            value += (static_cast<unsigned long long>(term.m) << 32) >> shift;
          }
        } else {
          // (V 2^x)^2 = V^2 2^(2 x), below 2^70.
          const uint32_t low = e.v * e.v, high = __umulhi(e.v, e.v);
          const uint32_t shift = 2 * x;
          const uint32_t w0 = low << shift;
          const uint32_t w1 = __funnelshift_l(low, high, shift);
          const uint32_t w2 = __funnelshift_l(high, 0u, shift);
          asm("add.cc.u32 %0, %0, %3; addc.cc.u32 %1, %1, %4; "
              "addc.u32 %2, %2, %5;"
              : "+r"(s0), "+r"(s1), "+r"(s2)
              : "r"(w0), "r"(w1), "r"(w2));
        }
      }
    }
    const bool first = (threadIdx.x & 31) == 0;
    if constexpr (kPass == Pass::kLargest) {
      MF_UNROLL
      for (int mask = 16; mask > 0; mask >>= 1) {
        value = max(value, __shfl_xor_sync(0xFFFFFFFFu, value, mask));
      }
      if (first) atomicMax(&out[0], value);
    } else if constexpr (kPass == Pass::kSum) {
      value = SumOfWarp(value);
      if (first) atomicAdd(&out[1], value);
    } else {
      // The words add apart, in 64 bits: no carry between the atomics.
      const unsigned long long t0 = SumOfWarp(s0), t1 = SumOfWarp(s1),
                               t2 = SumOfWarp(s2);
      if (first) {
        atomicAdd(&out[0], t0);
        atomicAdd(&out[1], t1);
        atomicAdd(&out[2], t2);
      }
    }
  }
}

struct SoftmaxChain : ExpTables {
  struct Params {
    const unsigned long long* scratch;
    int base;  // The exponent of a lattice integer.
  };
  struct Row {
    unsigned long long largest;
    Num inverse;  // 1 / the sum of the row.
    int base;
  };
  MF_DEVICE static Row RowOf(const Params& p, size_t row, const Tables& t) {
    const unsigned long long* words = p.scratch + row * kReductionWords;
    const unsigned long long total = words[1];
    // The sum is 2^(bits - 41) (1 + f), at least 1: the largest term is 1.
    const int bits = 64 - __clzll(static_cast<long long>(total));
    const uint32_t f = static_cast<uint32_t>((total << (64 - bits)) >> 31);
    Num inverse = ReciprocalOf(f, t);
    inverse.e += 41 - bits;
    return {words[0], inverse, p.base};
  }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& /*unused*/,
                               const Row& row, const Tables& t,
                               unsigned& /*unused*/) {
    return Multiplied(SoftmaxTerm(x, row.largest, row.base, t), row.inverse);
  }
};

struct RmsTables {
  ChainTables reciprocal;
  RootTables root;
};

struct RmsChain : PlainChain {
  using Tables = RmsTables;
  MF_DEVICE static void Load(Tables& t) {
    LoadChainTables(t.reciprocal);
    LoadRootTables(t.root);
  }
  struct Params {
    const unsigned long long* scratch;
    uint32_t cols;
    int base;  // The exponent of a lattice integer of x.
    uint32_t eps_mantissa;
    int eps_exponent;
  };
  struct Row {
    Num factor;  // 1 / sqrt(mean + eps).
  };
  // Returns a + b of two positive numbers, the sum of the halves cut to 32
  // bits (AddPositive of the reference).
  MF_DEVICE static Num AddPositive(Num a, Num b) {
    if (a.m == 0) return b;
    if (b.m == 0) return a;
    const bool larger = a.e != b.e ? a.e > b.e : a.m > b.m;
    const Num high = larger ? a : b;
    const Num low = larger ? b : a;
    const int shift = high.e - low.e;
    if (shift >= 64) return high;
    const unsigned long long sum =
        (static_cast<unsigned long long>(high.m) << 31) +
        ((static_cast<unsigned long long>(low.m) << 31) >> shift);
    return Normalized(
        Pair32{static_cast<uint32_t>(sum >> 32), static_cast<uint32_t>(sum)},
        high.e - 31, false);
  }
  MF_DEVICE static Row RowOf(const Params& p, size_t row, const Tables& t) {
    const unsigned long long* words = p.scratch + row * kReductionWords;
    const uint32_t w0 = static_cast<uint32_t>(words[0]);
    const unsigned long long middle = words[1] + (words[0] >> 32);
    const uint32_t w1 = static_cast<uint32_t>(middle);
    const uint32_t w2 = static_cast<uint32_t>(words[2] + (middle >> 32));
    // The top 32 bits of the sum of the squares and its length.
    uint32_t top;
    int bits;
    if (w2 != 0) {
      bits = 64 + Width(w2);
      top = __funnelshift_l(w1, w2, static_cast<uint32_t>(96 - bits));
    } else if (w1 != 0) {
      bits = 32 + Width(w1);
      top = __funnelshift_l(w0, w1, static_cast<uint32_t>(64 - bits));
    } else {
      bits = Width(w0);
      top = w0 << (32 - bits);
    }
    Num mean = Zero();
    if (bits != 0) {
      // 1 / N = 2^-(length - 1) / (1 + f).
      Num inverse_count = ReciprocalOf(FractionOf(p.cols), t.reciprocal);
      inverse_count.e -= Width(p.cols) - 1;
      mean = Multiplied(Num{top, 2 * p.base + bits - 32, false}, inverse_count);
    }
    const Num sum =
        AddPositive(mean, NumOf(p.eps_mantissa, p.eps_exponent, false));
    return {Rsqrt(sum.m, sum.e, false, t.root)};
  }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& g, const Row& row,
                               const Tables& /*unused*/, unsigned& /*unused*/) {
    if (x.k == 0 || g.k == 0) return Zero();
    return Multiplied(Normalized(MulWide32(x.v, g.v), x.exponent + g.exponent,
                                 x.negative != g.negative),
                      row.factor);
  }
};

// The result of softmax or RMSNorm from the words of the rows.
template <class Chain, int kBits, int kGainBits, bool kPeak>
__global__ void __launch_bounds__(kElementwiseThreads, Chain::kBlocksPerSm)
FromRows(Operand a, Operand gain, size_t rows, size_t cols, int ko,
         typename Chain::Params params, uint8_t* out_codes, uint8_t* out_scales,
         ActStrides out_strides, CodecStats* stats) {
  ElementwiseBody<Chain, kBits, kGainBits, kPeak, kElementwiseNone>(
      a, gain, rows, cols, ko, params, out_codes, out_scales, out_strides,
      nullptr, stats);
}

template <class Chain, int kBits, int kGainBits>
void LaunchFromRows(const FunctionCall& c,
                    const typename Chain::Params& params) {
  const dim3 grid = ElementwiseGrid(c.rows, c.cols);
  // The gain is one row for all the rows of a.
  Operand gain = c.b;
  gain.strides = ActStrides{0, 0};
  if (c.stats != nullptr) {
    FromRows<Chain, kBits, kGainBits, true>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, gain, c.rows, c.cols, c.ko, params, c.codes, c.scales,
            c.strides, c.stats);
  } else {
    FromRows<Chain, kBits, kGainBits, false>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(
            c.a, gain, c.rows, c.cols, c.ko, params, c.codes, c.scales,
            c.strides, c.stats);
  }
}

template <int kBits>
void RunSoftmaxRows(const FunctionCall& c, unsigned long long* scratch) {
  const dim3 grid = ReduceGrid(c.rows, c.cols);
  ReduceRows<Pass::kLargest, kBits>
      <<<grid, kReduceThreads, 0, c.stream>>>(c.a, c.rows, c.cols, scratch);
  ReduceRows<Pass::kSum, kBits>
      <<<grid, kReduceThreads, 0, c.stream>>>(c.a, c.rows, c.cols, scratch);
}

template <int kBits>
void RunSoftmax(const FunctionCall& c, const unsigned long long* scratch) {
  LaunchFromRows<SoftmaxChain, kBits, 0>(c, {scratch, c.a.exponent});
}

template <int kBits>
void RunRmsRows(const FunctionCall& c, unsigned long long* scratch) {
  ReduceRows<Pass::kSquares, kBits>
      <<<ReduceGrid(c.rows, c.cols), kReduceThreads, 0, c.stream>>>(
          c.a, c.rows, c.cols, scratch);
}

template <int kBits, int kGainBits>
void RunRmsNorm(const FunctionCall& c, const unsigned long long* scratch,
                uint32_t eps_mantissa, int eps_exponent) {
  LaunchFromRows<RmsChain, kBits, kGainBits>(
      c, {scratch, static_cast<uint32_t>(c.cols), c.a.exponent, eps_mantissa,
          eps_exponent});
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_REDUCE_CUH_
