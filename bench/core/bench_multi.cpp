// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Decode-once multi-vector kernel against the tiled GEMM for small N (4096 x N
// x 4096).
#include <chrono>
#include <print>

#include "../../tests/core/common.hpp"
#if !defined(__AVX2__)
#error "bench_multi needs AVX2: build with -march=native on a CPU that has it"
#endif
namespace {
double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
template <class F>
double Best(F f, int reps) {
  double b = 1e30;
  for (int i = 0; i < reps; ++i) {
    const double t = Now();
    f();
    b = std::min(b, Now() - t);
  }
  return b;
}
}  // namespace
int main() {
  std::mt19937 g(1);
  const size_t M = 4096, K = 4096;
  std::println("{:8} {:7} {:>5} {:>6} | {:>10} {:>8} | {:>10} {:>8}", "weights",
               "acts", "N", "block", "multi ms", "GB/s", "tiled ms", "GB/s");
  for (auto [fa, fb] : {std::pair<Format, Format>{Format::kMF4Q, Format::kMF6U},
                        {Format::kMF4Q, Format::kMF8Q},
                        {Format::kMF8Q, Format::kMF8Q}})
    for (const int block : {0, 32})
      for (const size_t N : {size_t(2), size_t(4), size_t(8), size_t(16),
                             size_t(32), size_t(64)}) {
        Tensor A = Make(g, M, K, fa, 0, block, kRandom),
               B = Make(g, N, K, fb, 0, block, kRandom);
        std::vector<i128> d(M * N);
        const bool i8 = detail::SelectPath(A, B) == detail::Path::kInt8;
        const double tm =
            N <= 16 ? Best(
                          [&] {
                            if (i8)
                              detail::DotsMulti<true>(A, B, d.data());
                            else
                              detail::DotsMulti<false>(A, B, d.data());
                          },
                          8)
                    : 0;
        const double tt = Best(
            [&] {
              if (i8)
                detail::DotsTiled<true>(A, B, d.data());
              else
                detail::DotsTiled<false>(A, B, d.data());
            },
            8);
        const double gb = double(A.StorageBytes()) / 1e9;
        std::println(
            "{:8} {:7} {:5} {:6} | {:10.3f} {:8.1f} | {:10.3f} {:8.1f}  {}",
            Name(fa), Name(fb), N, block, tm * 1e3, tm > 0 ? gb / tm : 0.0,
            tt * 1e3, gb / tt, i8 ? "int8" : "int16");
      }
}
