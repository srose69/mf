// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Prints "format code neg I h" for every code of every layout, for paper/scripts/crosscheck.py.
#include <cstdio>
#include "../mf.hpp"
int main() {
    using namespace mf;
    for (int f = 0; f < int(Format::Count); ++f) {
        const int w = bits_of(Format(f)), h = lattice_h(Format(f));
        for (uint32_t c = 0; c < (1u << w); ++c) {
            Value v = decode(Format(f), c);
            std::printf("%d %u %d %lld %d\n", f, c, int(v.neg), (long long)v.i, h);
        }
    }
}
