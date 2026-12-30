// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The product of two elements, from the definitions of the formats and from
// nothing else (no table of the library, no decoder, no SIMD): the weight
// element of a BSMF tensor (width w, code cw, relative code kappa of its
// block, row code rho) times the activation element (MF8-A or MF16-A code cx
// with the scale byte of its block of 32).
//
//   weight      (+/-) K_w[m] T[kappa] Q[rho]
//               K_w is ElementK(w, m) of the magnitude m (profile U) or
//               A[G] + J D[G] of the steps D of the tensor (profile Q,
//               LatticeIntQ), the sign is the top bit of the code
//   activation  (+/-) K_8[m] (mu 2^x)               MF8-A
//               (+/-) K_16[m] (mu 2^x)              MF16-A
//               mu 2^x = (8 + (byte & 7)) 2^((byte >> 3) & 15);
//               K_16 = m + max(0, m - 17408) of the 15-bit magnitude index m,
//               the sign is bit 15
//   acc         = T[kappa] (+/-) K_w (+/-) K_x mu 2^x
//               int64 (< 2^50 for one element of either width): the
//               contribution of one element to the dot product
//   exact       = Q[rho] acc
//               int128, the value that Out::exact holds (the sum over the
//               elements of a row is int128 for MF16-A activations)
//
// The tests run every code of every weight format against every code of the
// activations through these functions, and compare the kernels, gemm and
// gemv of this namespace with the sums of them.
#ifndef MF_KERNELS_REFERENCE_MUL_HPP_
#define MF_KERNELS_REFERENCE_MUL_HPP_

#include <cstddef>
#include <cstdint>

#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/mf16.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/formats/scale.hpp"

namespace mf::reference {

// Returns the lattice integer of a code of width `w` (sign-magnitude, the sign
// in bit w - 1): profile U of MF4, MF6 and MF8, the lattice of MF16-U for
// w = 16.
constexpr int32_t LatticeInt(int w, uint32_t code) {
  const uint32_t sign = uint32_t{1} << (w - 1);
  const uint32_t m = code & (sign - 1);
  const uint32_t k = w == 16 ? Mf16K(m) : static_cast<uint32_t>(ElementK(w, m));
  return (code & sign) != 0 ? -static_cast<int32_t>(k)
                            : static_cast<int32_t>(k);
}

// Returns the lattice integer of a code of width `w` (4, 6 or 8) in profile Q
// with the steps D = `steps`, from the definition: the range G and the position
// J of the magnitude m, K = A[G] + J D[G] with A[G] the sum of R D[g] below G.
constexpr int32_t LatticeIntQ(int w, const uint8_t* steps, uint32_t code) {
  const uint32_t sign = uint32_t{1} << (w - 1);
  const uint32_t m = code & (sign - 1);
  const uint32_t positions = static_cast<uint32_t>(kR(w));
  const uint32_t range = m / positions, position = m % positions;
  uint32_t start = 0;
  for (uint32_t g = 0; g < range; ++g) start += positions * steps[g];
  const uint32_t k = start + position * steps[range];
  return (code & sign) != 0 ? -static_cast<int32_t>(k)
                            : static_cast<int32_t>(k);
}

// Returns the lattice integer of a code of width `w` (4, 6, 8 or 16) of an MF
// weight tensor (formats/mfw.hpp) with the steps D = `steps` (H entries), from
// the definition of LatticeIntQ.
constexpr int32_t LatticeIntSteps(int w, const int32_t* steps, uint32_t code) {
  const uint32_t sign = uint32_t{1} << (w - 1);
  const uint32_t m = code & (sign - 1);
  const uint32_t positions = static_cast<uint32_t>(MfwPositions(w));
  const uint32_t range = m / positions, position = m % positions;
  int64_t start = 0;
  for (uint32_t g = 0; g < range; ++g) start += int64_t{positions} * steps[g];
  const int32_t k =
      static_cast<int32_t>(start + int64_t{position} * steps[range]);
  return (code & sign) != 0 ? -k : k;
}

// Returns mu 2^x of a scale byte of MF8-A or MF16-A.
constexpr int64_t ScaleMultiplier(uint8_t byte) {
  return int64_t{8 + (byte & 7)} * (int64_t{1} << ((byte >> 3) & 15));
}

// Returns the product of the lattice integers of a weight element (width `w`,
// code `cw`) and an activation element (`xw` bits: 8 or 16, code `cx`),
// weighted by tk = T[kappa]: without the scale of the activation block.
constexpr int64_t WeightedProduct(int w, uint32_t cw, int32_t tk, uint32_t cx,
                                  int xw = 8) {
  return int64_t{tk} * LatticeInt(w, cw) * LatticeInt(xw, cx);
}

// Returns acc of the two elements with the scale byte `byte` of the
// activation block (`xw` = 8: MF8-A, 16: MF16-A).
constexpr int64_t MulA(int w, uint32_t cw, int32_t tk, uint32_t cx,
                       uint8_t byte, int xw = 8) {
  return ScaleMultiplier(byte) * WeightedProduct(w, cw, tk, cx, xw);
}

// Returns acc of a weight element of the lattice integer `kw` (of either
// profile) and an activation element (`xw` bits, code `cx`), weighted by
// tk = T[kappa], with the scale byte `byte` of the activation block.
constexpr int64_t MulK(int32_t kw, int32_t tk, uint32_t cx, uint8_t byte,
                       int xw = 8) {
  return ScaleMultiplier(byte) * int64_t{tk} * kw * LatticeInt(xw, cx);
}

// Returns the exact value Q[rho] acc for the row code `rho`.
constexpr i128 MulExact(i128 acc, uint8_t rho) { return i128{kQ.q[rho]} * acc; }

// Returns the code of element `k` of row `r` of a BSMF tensor.
inline uint32_t ElementCode(const BsmfView& a, size_t r, size_t k) {
  return a.Code(r, k);
}

// Returns the relative code of block `j` of row `r`.
inline uint32_t RelativeCode(const BsmfView& a, size_t r, size_t j) {
  return a.Rel(r, j);
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_MUL_HPP_
