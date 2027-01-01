// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The cast of BSMF weights on the device (layout kLane, formats/bsmf.hpp) to
// elements of a floating-point type: rows x cols values K T[kappa] Q[rho] t /
// 256, the arithmetic of DecodeBsmf on the host. A cast, not a way to compute
// with the weights: the product reads the weights as they are.
#ifndef MF_KERNELS_CUDA_CODEC_WEIGHTS_CUH_
#define MF_KERNELS_CUDA_CODEC_WEIGHTS_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/codec/element.cuh"
#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

// The shape of a weight tensor in memory.
struct WeightShape {
  int width, block;
  unsigned rows, cols;
  unsigned element_stride;   // Bytes of the elements of a row.
  unsigned relative_stride;  // Bytes of the relative codes of a row.
};

// The regions and tables of a weight tensor in device memory; `lattice` is
// the K of every magnitude index of profile Q, null for profile U.
struct WeightData {
  const uint8_t* elements;
  const uint8_t* relative_codes;
  const uint8_t* row_codes;
  const int32_t* table_t;
  const int64_t* table_q;
  const int16_t* lattice;
  float tensor_scale;
};

// Returns the code of element `col` of the row whose chunks start at `row`.
MF_DEVICE uint32_t ElementCode(const uint8_t* row, int width, unsigned col) {
  const unsigned chunk = col / 32;
  const unsigned bit = (col % 32) * static_cast<unsigned>(width);
  const uint32_t* words = reinterpret_cast<const uint32_t*>(
      // The offset stays far below 2^32: a 32-bit multiply is enough.
      // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
      row + chunk * 32u * 4u * static_cast<unsigned>(width));
  // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  // The words of the chunk are those of its row in layout kLane.
  uint32_t code = words[bit / 32] >> (bit % 32);
  if (bit % 32 + static_cast<unsigned>(width) > 32) {
    code |= words[bit / 32 + 1] << (32 - bit % 32);
  }
  return code & ((1u << width) - 1);
}

// Returns the lattice integer of the magnitude index `m` in profile U.
MF_DEVICE int LatticeU(int width, int m) {
  const int positions = width == 4 ? 2 : (width == 6 ? 4 : 8);
  const int knee = (1 << (width - 2)) + positions;
  return m + (m > knee ? m - knee : 0);
}

// Returns the relative code of block `block` of the row `row`.
MF_DEVICE uint32_t RelativeCode(const uint8_t* relative_codes,
                                const WeightShape& shape, unsigned row,
                                unsigned block) {
  const unsigned chunk = block * static_cast<unsigned>(shape.block) / 32;
  unsigned unit = chunk, nibble = 0, unit_bytes = 1;
  if (shape.block == 32) {
    unit = chunk / 2;
    nibble = chunk % 2;
  } else {
    nibble = block - chunk * (32u / static_cast<unsigned>(shape.block));
    unit_bytes = shape.block == 8 ? 2u : 1u;
  }
  const uint8_t byte = relative_codes[(row / 32) * 32u * shape.relative_stride +
                                      unit * 32u * unit_bytes +
                                      (row % 32) * unit_bytes + nibble / 2];
  return (byte >> (4 * (nibble % 2))) & 15u;
}

// Writes the weights as elements of type `kType`, rows x cols; a thread takes
// one element.
template <Element kType>
__global__ void CastWeights(WeightData data, WeightShape shape, void* out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(shape.rows) * shape.cols) return;
  const unsigned row = static_cast<unsigned>(i / shape.cols);
  const unsigned col = static_cast<unsigned>(i % shape.cols);
  const uint8_t* row_elements =
      // The offset stays far below 2^32: a 32-bit multiply is enough.
      // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
      data.elements + (row / 32) * 32u * shape.element_stride +
      (row % 32) * 4u * static_cast<unsigned>(shape.width);
  // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  const uint32_t code = ElementCode(row_elements, shape.width, col);
  const uint32_t sign = 1u << (shape.width - 1);
  const int m = static_cast<int>(code & (sign - 1));
  const long long magnitude =
      data.lattice != nullptr ? data.lattice[m] : LatticeU(shape.width, m);
  const long long k = (code & sign) != 0 ? -magnitude : magnitude;
  const long long t =
      data.table_t[RelativeCode(data.relative_codes, shape, row,
                                col / static_cast<unsigned>(shape.block))];
  const double scale = static_cast<double>(data.table_q[data.row_codes[row]]) *
                       static_cast<double>(data.tensor_scale) / 256.0;
  StoreElement<kType>(out, i,
                      static_cast<float>(static_cast<double>(k * t) * scale));
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_CODEC_WEIGHTS_CUH_
