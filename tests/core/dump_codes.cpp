// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Prints "format code neg I h" for every code of every layout, for
// tests/reference/crosscheck.py.
#include <cstdio>
#include <print>

#include "mf/core/mf.hpp"
int main() {
  using namespace mf::core;
  for (int f = 0; f < int(Format::kCount); ++f) {
    const int w = BitsOf(Format(f)), h = LatticeH(Format(f));
    for (uint32_t c = 0; c < (1u << w); ++c) {
      const Value v = Decode(Format(f), c);
      std::println("{} {} {} {} {}", f, c, int(v.neg),
                   static_cast<long long>(v.i), h);
    }
  }
}
