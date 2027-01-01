// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scales of BSMF weights. A weight is (+/-) K[m] T[kappa] Q[rho] t / 256:
// the lattice integer K of the element (mf.hpp), the table T of the
// relative code kappa of its block, the lattice Q of the code rho of its row,
// and one float32 scale t per tensor. Everything but t is an integer.
#ifndef MF_FORMATS_SCALE_HPP_
#define MF_FORMATS_SCALE_HPP_

#include <cmath>

#include "mf/base.hpp"
// Profile::kQ is declared before the table kQ below, whatever the order of the
// includes of a caller (the other way round it would be shadowed).
#include "mf/formats/mf.hpp"

namespace mf {

// The relative code kappa is 4 bits; its table T has a range of q / 4 octaves
// with q a byte of the header, one per tensor.
constexpr int kQMin = 1, kQMax = 32;

// Returns in T[0 .. 15] the table of the relative code, the integers
// round(256 2^(-q k / 60)). T[0] = 256 and T[15] >= 1 for every q, and no value
// lies within 0.002 of a rounding boundary, so the computation in double gives
// the same table everywhere.
inline void RelTable(int q, int32_t* T) {
  for (int k = 0; k < 16; ++k) {
    T[k] = int32_t(std::lround(256.0 * std::exp2(-double(q * k) / 60.0)));
  }
}

// Longest row (cols) of a tensor: every int64 sum of a dot product stays below
// 2^62 for every width and both activation layouts (an element adds at most
// 182^2 256 15 2^15 < 2^42: MF8 weights against MF8-A activations at the
// largest scale byte).
constexpr size_t kMaxCols = size_t(1) << 20;

// The lattice of the row scales: 32 ranges of 8 positions with the step
// 2^floor(max(0, g - 1) / 2): the first three ranges have the step 1, then the
// step doubles every two ranges. q[rho] is the integer of the code rho.
struct RowScales {
  int64_t q[256]{};
  constexpr RowScales() {
    int64_t start = 0;
    for (int g = 0; g < 32; ++g) {
      const int64_t step = int64_t(1) << (g > 1 ? (g - 1) / 2 : 0);
      for (int j = 0; j < 8; ++j) q[g * 8 + j] = start + j * step;
      start += 8 * step;
    }
  }
};

inline constexpr RowScales kQ{};

}  // namespace mf

#endif  // MF_FORMATS_SCALE_HPP_
