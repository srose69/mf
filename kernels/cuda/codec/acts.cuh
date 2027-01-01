// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The encoders of activations on the device: rows x cols values of the caller
// (element.cuh) to MF-A, the codes and the scale byte of every block of 32
// values (the layout of ActView). The bytes are those of the host encoders
// (EncodeMf8a, EncodeMf16a: src/encode.cpp), bit for bit: the MF8-A rule
// of the host is defined in double arithmetic and is repeated operation by
// operation, the MF16-A rule is the exact integer one of formats/mf16a.cuh, on
// the bits of the values.
//
// A warp encodes one block of 32 values (a lane an element): the maximum, or
// the exponents of the block, come from shuffles. Kernels:
//   FindSmallestBlock  the smallest nonzero block scale of the tensor, which
//                      gives the exponent kx (encode.hpp: AutoKx); also
//                      flags non-finite values.
//   EncodeMf8a, EncodeMf16a  the codes and the scale bytes for a given kx.
//   MaxRowSums         the largest of the row sums of convert.cuh.
#ifndef MF_KERNELS_CUDA_CODEC_ACTS_CUH_
#define MF_KERNELS_CUDA_CODEC_ACTS_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/codec/element.cuh"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "mf/formats/mf16a.hpp"

namespace mf::cuda::kernels {

// The results of the passes over the activations, in device memory.
struct CodecStats {
  unsigned long long smallest_scale_bits;  // Bits of the smallest scale.
  unsigned long long largest_row_sum;
  unsigned non_finite;  // 1 if a value is NaN or infinite.
  int peak_length;      // The largest bit length of an element, see PeakLength.
  unsigned long long peak_high;  // The high and the low 64 bits of the largest
  unsigned long long peak_low;   // magnitude of the sums of a product.
};

constexpr int kCodecThreads = 256;  // Threads of a block: 8 warps of 32.

// Returns the maximum of `v` over the lanes of the warp.
MF_DEVICE double WarpMax(double v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmax(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

MF_DEVICE int WarpMin(int v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

MF_DEVICE int WarpMax(int v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

MF_DEVICE uint32_t WarpMax(uint32_t v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

MF_DEVICE unsigned long long WarpSum(unsigned long long v) {
  MF_UNROLL
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

// The position of a block in the tensor, from the warp that encodes it.
struct BlockPos {
  size_t row;
  size_t block;
  size_t first;  // Index of the first element of the block.
  unsigned lane;
  bool valid;  // False for a warp past the last block.
};

// Returns the block of the calling warp: blocks of 32 in rows of `cols`.
MF_DEVICE BlockPos BlockOfWarp(size_t rows, size_t cols) {
  const size_t warp =
      (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const size_t blocks = cols / 32;
  // Filled by the call below.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  BlockPos pos;
  pos.lane = threadIdx.x & 31;
  pos.valid = warp < rows * blocks;
  pos.row = pos.valid ? warp / blocks : 0;
  pos.block = pos.valid ? warp % blocks : 0;
  pos.first = pos.row * cols + pos.block * 32;
  return pos;
}

// ---------------------------------------------------------------- MF8-A

constexpr double kMf8aTopK = 182.0;  // The largest lattice integer of MF8.

// Returns the magnitude of a value as a double: its mantissa has at most 24
// bits, so the product with the power of two is exact (the MF8-A rule of the
// host encoder is defined in double arithmetic).
MF_DEVICE double MagnitudeOf(const Parts& parts) {
  return ldexp(static_cast<double>(parts.mantissa), parts.exponent);
}

// Returns the scale of a block of the largest magnitude `amax` in units of
// 2^kx, as in the host encoder: amax 32 / 182.
MF_DEVICE double Mf8aBlockScale(double amax) { return amax * 32.0 / kMf8aTopK; }

// Returns the lattice integer K of the magnitude index `m` of MF8 (profile U).
MF_DEVICE int Mf8LatticeK(int m) { return m + (m > 72 ? m - 72 : 0); }

// Returns the midpoint of the nodes `i` and `i + 1` of MF8, i < 127: the nodes
// are the integers up to 72 and the even integers above.
MF_DEVICE double Mf8Midpoint(int i) {
  return i < 72 ? static_cast<double>(i) + 0.5
                : static_cast<double>(2 * i - 71);
}

// Returns the index of the nearest node of MF8 to `y`: the number of midpoints
// below y, so that a value on a midpoint goes to the smaller node.
MF_DEVICE int NearestMf8(double y) {
  int low = 0, high = 127;
  while (low < high) {
    const int middle = (low + high) / 2;
    if (Mf8Midpoint(middle) < y) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

// Returns the scale byte 8 x + (mu - 8) of a block of the scale `q` (> 0) in
// units of 2^kx: the smallest mu 2^x, mu = 8 .. 15, not below it, x clamped to
// 0 .. 15; byte 0 for q = 0.
MF_DEVICE uint32_t Mf8aScaleByte(double q, int kx) {
  int mu = 8, x = 0;
  if (q > 0) {
    const double r = ldexp(q, -kx);
    if (r > 8) {
      int e = 0;
      frexp(r, &e);
      x = max(0, e - 4);
      mu = static_cast<int>(ceil(ldexp(r, -x)));
      if (mu > 15) {
        mu = 8;
        ++x;
      }
      if (mu < 8) mu = 8;
      if (x > 15) {
        x = 15;
        mu = 15;
      }
    }
  }
  return static_cast<uint32_t>(8 * x + (mu - 8));
}

// Returns mu 2^x of a scale byte.
MF_DEVICE unsigned long long ScaleMultiplier(uint32_t byte) {
  return static_cast<unsigned long long>(8 + (byte & 7)) << ((byte >> 3) & 15);
}

// The strides of an activation tensor in memory (the layout of ActView): the
// bytes of a row of codes and of a row of scale bytes.
struct ActStrides {
  size_t code_bytes;
  size_t scale_bytes;
};

// Encodes the values of the rows into MF8-A codes (a byte, the sign in bit 7)
// and scale bytes with the exponent `kx`.
template <Element kType>
__global__ void EncodeMf8a(const void* x, size_t rows, size_t cols, int kx,
                           uint8_t* codes, uint8_t* scales,
                           ActStrides strides) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  const Parts parts = LoadParts<kType>(x, pos.first + pos.lane);
  const double magnitude = MagnitudeOf(parts);
  const double q = Mf8aBlockScale(WarpMax(magnitude));
  const uint32_t byte = Mf8aScaleByte(q, kx);
  const double scale = ldexp(static_cast<double>(8 + (byte & 7)),
                             static_cast<int>((byte >> 3) & 15) + kx);
  const int m = NearestMf8(magnitude * 32.0 / scale);
  codes[pos.row * strides.code_bytes + pos.block * 32 + pos.lane] =
      static_cast<uint8_t>(m | ((parts.negative && m > 0) ? 0x80 : 0));
  if (pos.lane == 0) {
    scales[pos.row * strides.scale_bytes + pos.block] =
        static_cast<uint8_t>(byte);
  }
}

// ---------------------------------------------------------------- MF16-A

// Returns the length in bits of `a` (0 for 0).
MF_DEVICE int BitLength64(unsigned long long a) {
  return a == 0 ? 0 : 64 - __clzll(static_cast<long long>(a));
}

// A value as mant 2^e with |mant| < 2^53, as the host encoder splits it.
struct Split {
  long long mant;
  int e;
};

// Returns the value with its mantissa shifted up to 53 bits, the form the
// host encoder takes from a double (the common exponent of a block depends on
// it): mant 2^e is the same number.
MF_DEVICE Split Normalize53(const Parts& parts) {
  if (parts.mantissa == 0) return Split{0, 0};
  const int shift = 53 - (32 - __clz(static_cast<int>(parts.mantissa)));
  const long long mant = static_cast<long long>(parts.mantissa) << shift;
  return Split{parts.negative ? -mant : mant, parts.exponent - shift};
}

// Encodes the values of the rows into MF16-A codes (16 bits, the sign in bit
// 15; rows of strides.code_bytes bytes) and scale bytes with the exponent `kx`:
// the scale byte of a block is the smallest that clips nothing (the maximum
// over its elements of Mf16aNeed), the codes the nearest nodes, on the exact
// binary values (Mf16aCode); the common exponent of the block is Eb.
template <Element kType>
__global__ void EncodeMf16a(const void* x, size_t rows, size_t cols, int kx,
                            uint8_t* codes, uint8_t* scales,
                            ActStrides strides) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  uint16_t* code =
      reinterpret_cast<uint16_t*>(codes + pos.row * strides.code_bytes) +
      pos.block * 32 + pos.lane;
  uint8_t* scale = scales + pos.row * strides.scale_bytes + pos.block;
  const Split s = Normalize53(LoadParts<kType>(x, pos.first + pos.lane));
  const unsigned long long a =
      s.mant < 0 ? 0ULL - static_cast<unsigned long long>(s.mant)
                 : static_cast<unsigned long long>(s.mant);
  const int element_e = s.e + 13 - kx;
  const int lowest = WarpMin(s.mant != 0 ? element_e : INT32_MAX);
  const int top = WarpMax(s.mant != 0 ? element_e + BitLength64(a) : INT32_MIN);
  if (top == INT32_MIN) {  // An all-zero block: byte 0, codes 0.
    *code = 0;
    if (pos.lane == 0) *scale = 0;
    return;
  }
  const int common = max(lowest, top - 70);
  const int shift = element_e - common;
  const U128 base{static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), 0,
                  0};
  U128 magnitude{0, 0, 0, 0};
  if (s.mant != 0) {
    magnitude = shift >= 0
                    ? ShiftLeft(base, shift)
                    : (-shift >= 64 ? magnitude : ShiftRight(base, -shift));
  }
  const uint32_t byte = WarpMax(ScaleByteNeeded(magnitude, common + 3));
  *code = RoundMf16A(SignedProduct{magnitude, s.mant < 0}, common, byte);
  if (pos.lane == 0) *scale = static_cast<uint8_t>(byte);
}

// ---------------------------------------------------------------- statistics

// Folds the scale of every block of the tensor into the smallest nonzero one
// (the scales are positive doubles, so their bits order like their values) and
// flags non-finite values. The scale of a block is amax 32 / 182 (MF8-A) or
// amax 65536 / 48126 (MF16-A), as in the host encoders.
template <Element kType, int kBits>
__global__ void FindSmallestBlock(const void* x, size_t rows, size_t cols,
                                  CodecStats* stats) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  const Parts parts = LoadParts<kType>(x, pos.first + pos.lane);
  if (!parts.finite) atomicOr(&stats->non_finite, 1u);
  const double amax = WarpMax(MagnitudeOf(parts));
  if (pos.lane != 0) return;
  const double q = kBits == 8 ? Mf8aBlockScale(amax)
                              : amax * 65536.0 / static_cast<double>(kMf16Kmax);
  if (amax > 0) {
    atomicMin(&stats->smallest_scale_bits,
              static_cast<unsigned long long>(__double_as_longlong(q)));
  }
}

// Folds the row sums into their maximum, in one block of kThreads threads (a
// template so that every file that includes this header may instantiate it).
template <int kThreads>
__global__ void __launch_bounds__(kThreads) MaxRowSums(
    const unsigned long long* row_sums, size_t rows, CodecStats* stats) {
  unsigned long long best = 0;
  for (size_t r = threadIdx.x; r < rows; r += kThreads) {
    best = max(best, row_sums[r]);
  }
  atomicMax(&stats->largest_row_sum, best);
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_CODEC_ACTS_CUH_
