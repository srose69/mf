// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF8-A activations for the Intel kernels (formats/mf8a.hpp of the library):
// the int16 words that one code gives to a kernel. An MF8-A code is a sign
// and a magnitude index of profile U; the word is the lattice integer K
// (|K| <= 182). The scale byte of the block of 32 is not part of the word.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF8A_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF8A_HPP_

#include <cstddef>
#include <cstdint>

#include "mf/formats/mf.hpp"

namespace mf::intel {

// The words of an MF8-A element: one plane, the lattice integer itself.
class Mf8aWords {
 public:
  // The int16 words that an element puts in a pair of elements.
  static constexpr int kPlanes = 1;

  // Stores the word of the element with code `code` in `pair_words[odd]`:
  // `pair_words` points to the words of its pair of elements (2 kPlanes int16),
  // `odd` is 0 for the first element of the pair and 1 for the second.
  void Store(uint32_t code, int16_t* pair_words, size_t odd) const {
    pair_words[odd] = lut_.v[code];
  }

 private:
  Lut lut_ = MakeLut(8);
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF8A_HPP_
