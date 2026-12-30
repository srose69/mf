// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF4: weights of 4 bits, a sign and three magnitude bits; profile U with
// H = 4 ranges of R = 2 positions, the knee m0 = 6 and the largest lattice
// integer 8: K = 0, 1, ..., 6, 8 (step 1 up to the knee, step 2 above it). With
// a 4-bit relative code per block of B values and an 8-bit row code, BSMF4
// takes 4 + 4 / B bits per weight plus one byte per row.
#ifndef MF_FORMATS_BSMF4_HPP_
#define MF_FORMATS_BSMF4_HPP_

#include "mf/formats/bsmf.hpp"

namespace mf {

template <int kB>
using Bsmf4 = Bsmf<4, kB>;
using Bsmf4B8 = Bsmf4<8>;
using Bsmf4B16 = Bsmf4<16>;
using Bsmf4B32 = Bsmf4<32>;

static_assert(kR(4) == 2 && ElementK(4, 6) == 6 && ElementK(4, 7) == 8,
              "BSMF4 lattice");

}  // namespace mf

#endif  // MF_FORMATS_BSMF4_HPP_
