// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The encoding of the exact sums of a product into MF16-A on the device: the
// sums are signed 128-bit integers, `exponent` the exponent E of their unit
// against the output unit 2^(ko - 13) (the rule of the output of a product,
// formats/mf16a.cuh). A warp takes a block of 32 consecutive outputs of a
// token (a lane an output): the scale byte of the block is the maximum of the
// bytes its sums need (a shuffle), the codes the nearest nodes. The results are
// those of Mf16aEncode (out.hpp), bit for bit.
#ifndef MF_KERNELS_CUDA_OPS_SUMS_CUH_
#define MF_KERNELS_CUDA_OPS_SUMS_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/mf16a.cuh"

namespace mf::cuda::kernels {

// Returns the sum `index` of an array of signed 128-bit integers, each as four
// 32-bit limbs (two's complement, the low limb first), as its magnitude and
// sign: one 16-byte load, and the negation of a negative sum by four 32-bit
// steps with a carry.
MF_DEVICE SignedProduct SumAt(const uint4* sums, size_t index) {
  const uint4 limbs = sums[index];
  const bool negative = (limbs.w >> 31) != 0;
  if (!negative) {
    return SignedProduct{U128{limbs.x, limbs.y, limbs.z, limbs.w}, false};
  }
  const uint64_t x = uint64_t{~limbs.x} + 1;
  const uint64_t y = uint64_t{~limbs.y} + (x >> 32);
  const uint64_t z = uint64_t{~limbs.z} + (y >> 32);
  const uint64_t w = uint64_t{~limbs.w} + (z >> 32);
  return SignedProduct{U128{static_cast<uint32_t>(x), static_cast<uint32_t>(y),
                            static_cast<uint32_t>(z), static_cast<uint32_t>(w)},
                       true};
}

// Returns the high and the low 64 bits of the magnitude of a sum.
MF_DEVICE unsigned long long HighOf(const U128& magnitude) {
  return (static_cast<unsigned long long>(magnitude.w3) << 32) | magnitude.w2;
}
MF_DEVICE unsigned long long LowOf(const U128& magnitude) {
  return (static_cast<unsigned long long>(magnitude.w1) << 32) | magnitude.w0;
}

// The largest magnitude of `count` sums, in two passes into `stats` (zeroed
// before the first): PeakHigh takes the maximum of the high 64 bits, PeakLow
// the maximum of the low 64 bits among the sums with that high part.
__global__ void PeakHigh(const uint4* sums, size_t count, CodecStats* stats) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    atomicMax(&stats->peak_high, HighOf(SumAt(sums, i).magnitude));
  }
}
__global__ void PeakLow(const uint4* sums, size_t count, CodecStats* stats) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  const unsigned long long high = stats->peak_high;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const U128 magnitude = SumAt(sums, i).magnitude;
    if (HighOf(magnitude) == high)
      atomicMax(&stats->peak_low, LowOf(magnitude));
  }
}

// Encodes `tokens` rows of `features` sums (index token * features + feature)
// into MF16-A: the codes and the scale bytes in the rows of `strides`. The
// outputs of the last block past `features` are not written.
__global__ void EncodeSums(const uint4* sums, size_t tokens, size_t features,
                           int exponent, uint8_t* codes, uint8_t* scales,
                           ActStrides strides) {
  const size_t warp =
      (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const size_t blocks = (features + 31) / 32;
  if (warp >= tokens * blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const size_t token = warp / blocks;
  const size_t block = warp % blocks;
  const size_t feature = block * 32 + static_cast<size_t>(lane);
  const bool valid = feature < features;
  const SignedProduct value = valid ? SumAt(sums, token * features + feature)
                                    : SignedProduct{U128{0, 0, 0, 0}, false};
  const uint32_t byte = WarpMax(ScaleByteNeeded(value.magnitude, exponent + 3));
  if (valid) {
    uint16_t* out =
        reinterpret_cast<uint16_t*>(codes + token * strides.code_bytes);
    out[feature] = RoundMf16A(value, exponent, byte);
  }
  if (lane == 0) {
    scales[token * strides.scale_bytes + block] = static_cast<uint8_t>(byte);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_SUMS_CUH_
