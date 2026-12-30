// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF8: weights of 8 bits, a sign and seven magnitude bits; profile U with
// H = 16 ranges of R = 8 positions, the knee m0 = 72 and the largest lattice
// integer 182: K = 0, 1, ..., 72, 74, ..., 182 (step 1 up to the knee, step 2
// above it). With a 4-bit relative code per block of B values and an 8-bit row
// code, BSMF8 takes 8 + 4 / B bits per weight plus one byte per row.
#ifndef MF_FORMATS_BSMF8_HPP_
#define MF_FORMATS_BSMF8_HPP_

#include "mf/formats/bsmf.hpp"

namespace mf {

template <int kB>
using Bsmf8 = Bsmf<8, kB>;
using Bsmf8B8 = Bsmf8<8>;
using Bsmf8B16 = Bsmf8<16>;
using Bsmf8B32 = Bsmf8<32>;

static_assert(kR(8) == 8 && ElementK(8, 72) == 72 && ElementK(8, 73) == 74 &&
                  ElementK(8, 127) == 182,
              "BSMF8 lattice");

}  // namespace mf

#endif  // MF_FORMATS_BSMF8_HPP_
