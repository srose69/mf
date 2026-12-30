// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF6: weights of 6 bits, a sign and five magnitude bits; profile U with
// H = 8 ranges of R = 4 positions, the knee m0 = 20 and the largest lattice
// integer 42: K = 0, 1, ..., 20, 22, ..., 42 (step 1 up to the knee, step 2
// above it). With a 4-bit relative code per block of B values and an 8-bit row
// code, BSMF6 takes 6 + 4 / B bits per weight plus one byte per row.
#ifndef MF_FORMATS_BSMF6_HPP_
#define MF_FORMATS_BSMF6_HPP_

#include "mf/formats/bsmf.hpp"

namespace mf {

template <int kB>
using Bsmf6 = Bsmf<6, kB>;
using Bsmf6B8 = Bsmf6<8>;
using Bsmf6B16 = Bsmf6<16>;
using Bsmf6B32 = Bsmf6<32>;

static_assert(kR(6) == 4 && ElementK(6, 20) == 20 && ElementK(6, 21) == 22 &&
                  ElementK(6, 31) == 42,
              "BSMF6 lattice");

}  // namespace mf

#endif  // MF_FORMATS_BSMF6_HPP_
