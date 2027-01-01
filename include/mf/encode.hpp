// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The encoders: floating-point tensors (row-major, finite values) to the bytes
// of BSMF weights and of MF8-A and MF16-A activations, and the activations
// back to values. Elements round to the nearest node, ties toward the smaller
// magnitude. Non-finite values and invalid shapes throw std::invalid_argument.
#ifndef MF_ENCODE_HPP_
#define MF_ENCODE_HPP_

#include <cmath>
#include <vector>

#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf16a.hpp"
#include "mf/formats/mf8a.hpp"

namespace mf {

// The options of the BSMF encoder.
struct BsmfOptions {
  // The layout of the elements.
  Layout layout = Layout::kLane;
  // Profile Q: the steps D[0 .. H - 1], one byte per range. When it is null,
  // `profile` chooses the lattice of the elements.
  const uint8_t* steps = nullptr;
  // kU: the lattice of profile U. kQ without `steps`: the encoder fits the
  // steps to the weights.
  Profile profile = Profile::kU;
};

// Encodes the weights `w` (rows x cols) as BSMF of width 4, 6 or 8 with blocks
// of 8, 16 or 32 values (cols % block == 0). The row scale puts the largest
// block of a row on the top node; the range q of the relative code and the code
// of every block give the smallest squared error, found by a search in float32
// (kernels/reference/bsmf_search.hpp). The header, the tensor scale and the
// steps equal those of tests/reference/bsmf_bytes.py for the same doubles and
// steps; the code of the scale of a row is that of the reference or one or two
// steps from it where that lowers the squared error of the row; the squared
// error is within a tolerance of that of the exhaustive search of the reference
// (a large tensor chooses the range q on a sample of its rows), and the bytes
// are the same on every CPU and thread count.
//
// Profile Q without given steps: the steps are found by two searches over
// integer steps that minimize the squared error of the encoding of a sample of
// the weights (at most 32 rows and 512 columns), starting from the steps of
// profile U; the table with the lower error is kept. The search is
// deterministic.
std::vector<uint8_t> EncodeBsmf(const double* w, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options);
std::vector<uint8_t> EncodeBsmf(const float* w, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options);

// Encodes the weights for the format `W` (Bsmf<kWidth, kBlock>).
template <class W, class T>
std::vector<uint8_t> Encode(const T* w, size_t rows, size_t cols,
                            const BsmfOptions& options = {}) {
  return EncodeBsmf(w, rows, cols, W::kWidth, W::kBlock, options);
}

// Encodes the activations `x` (rows x cols, cols % 32 == 0) as MF8-A: one scale
// byte per block of 32 values, the smallest that clips nothing. Without `kx`
// the exponent puts the smallest nonzero block at the scale byte 0; with `kx` a
// block depends on its own values alone, so a row is encoded the same in every
// batch (blocks below 8 2^kx take the scale of the byte 0, blocks above
// 15 2^(kx + 15) saturate).
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols);
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols);
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols,
                                int kx);
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols,
                                int kx);

// Encodes the activations `x` as MF16-A, the same with 16-bit codes. The scale
// byte of a block and the codes follow the rule of the MF16-A output of a
// product (formats/mf16a.hpp) on the exact binary values of x, so the output
// of a layer is its own encoding when it is read as the activations of the next
// one.
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols);
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols);
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols,
                                 int kx);
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols,
                                 int kx);

// Encodes the activations as the format `A` (mf8a or mf16a).
template <class A, class T>
std::vector<uint8_t> EncodeActs(const T* x, size_t rows, size_t cols) {
  return A::kWidth == 8 ? EncodeMf8a(x, rows, cols)
                        : EncodeMf16a(x, rows, cols);
}

// Writes the values of the activation tensor `x` (rows x cols floats) into
// `out`. The values are exact: K mu takes at most 20 bits.
void DecodeActs(const ActView& x, float* out);

// Returns the exponent kx that puts the block of the smallest nonzero scale
// `smallest_scale` at the scale byte 0: the automatic kx of EncodeMf8a and
// EncodeMf16a. The scale of a block is amax 32 / 182 for MF8-A and
// amax 65536 / 48126 for MF16-A. Returns 0 for no nonzero block.
inline int AutoKx(double smallest_scale) {
  if (!(smallest_scale > 0)) return 0;
  int e;
  const double f = std::frexp(smallest_scale / 8.0, &e);
  return f == 0.5 ? e - 1 : e;  // ceil(log2(smallest_scale / 8)).
}

}  // namespace mf

#endif  // MF_ENCODE_HPP_
