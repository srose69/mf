// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Kernels over activation tensors that are already MF-A (MF8-A or MF16-A, the
// layout of ActView: rows of codes, rows of scale bytes), whatever produced
// them, an encoder or the output of a product:
//   SplitPlanes   the int8 planes of V = K mu that the product kernels read
//                 (MF8-A: two, V = x0 + 2^7 x1; MF16-A: three, V = x0 + 2^7 x1
//                 + 2^14 x2, the sign on every plane);
//   RowSums       the sum over a row of |K| mu 2^x, the bound of the output
//                 scale (mf::ActivationL1), and MaxRowSums;
//   CastActs      the values as float32, float16 or bfloat16 (a cast, as
//                 DecodeActs of the host).
#ifndef MF_KERNELS_CUDA_CODEC_CONVERT_CUH_
#define MF_KERNELS_CUDA_CODEC_CONVERT_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/codec/element.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/mf16.cuh"

namespace mf::cuda::kernels {

// The element of a tensor of `kBits`-bit codes: its signed lattice integer K
// and the scale multiplier mu 2^x of its block.
template <int kBits>
MF_DEVICE int SignedLattice(const uint8_t* row_codes, size_t k) {
  if constexpr (kBits == 8) {
    const uint32_t code = row_codes[k];
    const int value = Mf8LatticeK(static_cast<int>(code & 0x7F));
    return (code & 0x80) != 0 ? -value : value;
  } else {
    const uint32_t code = reinterpret_cast<const uint16_t*>(row_codes)[k];
    const int value = static_cast<int>(Mf16K(code & 0x7FFFu));
    return (code & 0x8000u) != 0 ? -value : value;
  }
}

// Writes the planes of the tensor into `planes`: rows x cols int8 per plane,
// the planes one after the other, of V = K mu with the multiplier mu of the
// scale byte of the block. A thread takes one element.
template <int kBits>
__global__ void SplitPlanes(const uint8_t* codes, const uint8_t* scales,
                            size_t rows, size_t cols, ActStrides strides,
                            int8_t* planes) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  const size_t row = i / cols, k = i % cols;
  const int value = SignedLattice<kBits>(codes + row * strides.code_bytes, k);
  const int mu = 8 + (scales[row * strides.scale_bytes + k / 32] & 7);
  const size_t plane = rows * cols;
  const int sign = value < 0 ? -1 : 1,
            magnitude = (value < 0 ? -value : value) * mu;
  planes[i] = static_cast<int8_t>(sign * (magnitude & 127));
  if constexpr (kBits == 8) {
    planes[plane + i] = static_cast<int8_t>(sign * (magnitude >> 7));
  } else {
    planes[plane + i] = static_cast<int8_t>(sign * ((magnitude >> 7) & 127));
    planes[2 * plane + i] = static_cast<int8_t>(sign * (magnitude >> 14));
  }
}

// Adds the sums of |K| mu 2^x of the blocks of the tensor to `row_sums` (one
// per row, zeroed by the caller). A warp takes a block.
template <int kBits>
__global__ void RowSums(const uint8_t* codes, const uint8_t* scales,
                        size_t rows, size_t cols, ActStrides strides,
                        unsigned long long* row_sums) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  const int value = SignedLattice<kBits>(codes + pos.row * strides.code_bytes,
                                         pos.block * 32 + pos.lane);
  const unsigned long long magnitude =
      static_cast<unsigned long long>(value < 0 ? -value : value);
  const uint32_t byte = scales[pos.row * strides.scale_bytes + pos.block];
  const unsigned long long sum = WarpSum(magnitude * ScaleMultiplier(byte));
  if (pos.lane == 0) atomicAdd(&row_sums[pos.row], sum);
}

// Folds the order of magnitude of the elements into stats->peak_length (the
// caller sets it to INT32_MIN): an element V 2^x (V = K mu) is below 2^(bit
// length of V + x), and the largest such length of the tensor bounds its values
// by 2^(peak_length + kx - h). A warp takes a block.
template <int kBits>
__global__ void PeakLength(const uint8_t* codes, const uint8_t* scales,
                           size_t rows, size_t cols, ActStrides strides,
                           CodecStats* stats) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  const int value = SignedLattice<kBits>(codes + pos.row * strides.code_bytes,
                                         pos.block * 32 + pos.lane);
  const uint32_t byte = scales[pos.row * strides.scale_bytes + pos.block];
  const unsigned long long v =
      static_cast<unsigned long long>(value < 0 ? -value : value) *
      (8 + (byte & 7));
  const int length = v == 0 ? INT32_MIN
                            : 64 - __clzll(static_cast<long long>(v)) +
                                  static_cast<int>((byte >> 3) & 15);
  const int peak = WarpMax(length);
  if (pos.lane == 0 && peak != INT32_MIN) atomicMax(&stats->peak_length, peak);
}

// Writes the values of the tensor as elements of type `kType`: K mu 2^x
// 2^(kx - 5) (MF8-A) or 2^(kx - 16) (MF16-A), exact in float32.
template <Element kType, int kBits>
__global__ void CastActs(const uint8_t* codes, const uint8_t* scales,
                         size_t rows, size_t cols, ActStrides strides, int kx,
                         void* out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  const size_t row = i / cols, k = i % cols;
  const int value = SignedLattice<kBits>(codes + row * strides.code_bytes, k);
  const uint32_t byte = scales[row * strides.scale_bytes + k / 32];
  const float product =
      static_cast<float>(static_cast<long long>(value) *
                         static_cast<long long>(ScaleMultiplier(byte)));
  StoreElement<kType>(out, i, ldexpf(product, kx - (kBits == 16 ? 16 : 5)));
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_CODEC_CONVERT_CUH_
