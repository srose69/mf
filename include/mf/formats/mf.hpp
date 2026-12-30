// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF family: the element lattices of MF4, MF6 and MF8 (paper, section
// "Code and grid"); the weights of BSMF (bsmf.hpp) and the activations
// (mf8a.hpp, mf16a.hpp) are built on them.
// A code of width w is a sign bit and a magnitude index m of w - 1 bits. The
// index splits into the range G = m / R, of H ranges, and the position
// J = m % R, with (H, R) fixed by the width:
//
//   width   4   6   8
//   H       4   8  16
//   R       2   4   8
//
// A lattice is given by a table D[0 .. H - 1] of positive integers, the steps:
// with A[0] = 0 and A[g + 1] = A[g] + R D[g], the lattice integer of the code
// is K(m) = A[G] + J D[G], and the value is (+/-) K(m) 2^-h.
//
//   Profile U  D = (1, ..., 1, 2, ..., 2), 1 up to the range H / 2, 2 above.
//              No table is stored: K(m) = m + max(0, m - m0) with the knee
//              m0 = 2^(w - 2) + R.
//   Profile Q  D is an arbitrary table, stored in the header of the tensor
//              (BSMF, bsmf.hpp), one byte per range.
#ifndef MF_FORMATS_MF_HPP_
#define MF_FORMATS_MF_HPP_

#include <stdexcept>

#include "mf/base.hpp"

namespace mf {

enum class Profile : uint8_t { kU = 0, kQ = 1 };

// Returns the largest lattice integer of a lattice of width `w` that the
// kernels take; a table of steps above it is rejected. MF4: 127, one int8
// plane of the lattice integers. MF6 and MF8: 1440 = floor(2^31 / (256 32
// 182)), two int8 planes K = k0 + 128 k1, and the weighted sum T d of a block
// of 32 against an MF8-A activation (|K_x| <= 182, T <= 256) stays below 2^31.
constexpr int32_t MaxElement(int w) { return w == 4 ? 127 : 1440; }

// Returns the positions per range R of the width `w`.
constexpr int kR(int w) { return w == 4 ? 2 : w == 6 ? 4 : 8; }

// Returns the ranges H of the width `w`.
constexpr int kH(int w) { return w == 4 ? 4 : w == 6 ? 8 : 16; }

// Returns the lattice integer K of magnitude index `m` in profile U.
constexpr int32_t ElementK(int w, uint32_t m) {
  const uint32_t knee = (1u << (w - 2)) + uint32_t(kR(w));
  return int32_t(m + (m > knee ? m - knee : 0));
}

// The lattice of one width and one step table: the lattice integer of every
// magnitude index.
struct ElementLattice {
  int w = 0;
  uint8_t steps[16] = {};  // D[0 .. H - 1].
  int32_t k[128] = {};     // K(m) for m < 2^(w - 1).

  // Returns the number of magnitude indices, 2^(w - 1).
  [[nodiscard]] size_t Count() const { return size_t(1) << (w - 1); }

  // Returns the largest lattice integer.
  [[nodiscard]] int32_t Top() const { return k[Count() - 1]; }

  // Returns the signed lattice integer of the code `code` of w bits.
  [[nodiscard]] int32_t SignedK(uint32_t code) const {
    const uint32_t sign = 1u << (w - 1);
    const int32_t value = k[code & (sign - 1)];
    return (code & sign) != 0 ? -value : value;
  }
};

// Returns the lattice of the width `w` with the steps D[0 .. H - 1] = `steps`.
// Throws std::invalid_argument for a step of 0 or a lattice integer above
// MaxElement(w).
inline ElementLattice MakeLattice(int w, const uint8_t* steps) {
  ElementLattice lattice;
  lattice.w = w;
  const int ranges = kH(w), positions = kR(w);
  int32_t start = 0;
  for (int g = 0; g < ranges; ++g) {
    if (steps[g] == 0) throw std::invalid_argument("BSMF: a step of 0");
    lattice.steps[g] = steps[g];
    for (int j = 0; j < positions; ++j) {
      lattice.k[g * positions + j] = start + j * int32_t(steps[g]);
    }
    start += positions * int32_t(steps[g]);
  }
  if (lattice.Top() > MaxElement(w)) {
    throw std::invalid_argument("BSMF: a lattice integer above the limit");
  }
  return lattice;
}

// Returns the steps of profile U for the width `w` in `steps`.
inline void StepsU(int w, uint8_t* steps) {
  for (int g = 0; g < kH(w); ++g) steps[g] = g <= kH(w) / 2 ? 1 : 2;
}

// Returns the lattice of profile U of the width `w`.
inline ElementLattice MakeLatticeU(int w) {
  uint8_t steps[16] = {};
  StepsU(w, steps);
  return MakeLattice(w, steps);
}

// The signed lattice integer of every code of a lattice.
struct Lut {
  int16_t v[256];
};

// Returns the signed lattice integer of every code of `lattice`.
inline Lut MakeLut(const ElementLattice& lattice) {
  Lut lut{};
  for (uint32_t code = 0; code < (1u << lattice.w); ++code) {
    lut.v[code] = int16_t(lattice.SignedK(code));
  }
  return lut;
}

// Returns the signed lattice integer of every code of profile U, width `w`.
inline Lut MakeLut(int w) { return MakeLut(MakeLatticeU(w)); }

}  // namespace mf

#endif  // MF_FORMATS_MF_HPP_
