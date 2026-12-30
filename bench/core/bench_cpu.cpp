// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// CPU kernel speed: GEMV (GB/s of weights) and GEMM (GOP/s, one MAC = 2
// operations). Usage: ./bench_cpu [all|gemv|gemm|skinny]   (OMP_NUM_THREADS
// selects the thread count)
#include <chrono>
#include <cstdlib>
#include <print>
#include <tuple>

#include "../../tests/core/common.hpp"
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
// The number of threads the kernels use (OMP_NUM_THREADS or all).
int UsedThreads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
}  // namespace
int main(int argc, char** argv) {
  std::mt19937 g(1);
  const std::string mode = argc > 1 ? argv[1] : "all";
  if (mode == "all" || mode == "gemv") {
    std::println("GEMV, threads: {}", UsedThreads());
    std::println("{:8} {:7} {:>6} {:>6} {:>9} {:>9} {:>9}", "weights", "acts",
                 "M", "K", "block", "ms", "GB/s");
    for (auto [M, K] : {std::pair<size_t, size_t>{4096, 4096}, {14336, 4096}})
      for (const Format fa :
           {Format::kMF4Q, Format::kMF6U, Format::kMF6Q, Format::kMF8Q})
        for (const Format fx : {Format::kMF6U, Format::kMF8Q})
          for (const int block : {0, 32, 128}) {
            Tensor A = Make(g, M, K, fa, 0, block, kRandom),
                   x = Make(g, 1, K, fx, 0, block, kRandom);
            std::vector<i128> dots(M);
            const double t = Best([&] { GemvDots(A, x, dots.data()); }, 20);
            const double gb = double(A.StorageBytes()) / t / 1e9;
            std::println("{:8} {:7} {:6} {:6} {:9} {:9.3f} {:9.1f}  {}",
                         Name(fa), Name(fx), M, K, block, t * 1e3, gb,
                         detail::PathName(detail::SelectPath(A, x)));
          }
  }
  if (mode == "all" || mode == "gemm") {
    std::println("GEMM, threads: {}", UsedThreads());
    std::println("{:8} {:7} {:>5} {:>5} {:>5} {:>6} {:>9} {:>9}", "weights",
                 "acts", "M", "N", "K", "block", "ms", "GOP/s");
    for (const size_t N : {size_t(16), size_t(512)})
      for (const Format fa :
           {Format::kMF4Q, Format::kMF6U, Format::kMF6Q, Format::kMF8Q})
        for (const Format fb : {Format::kMF6U, Format::kMF8Q})
          for (const int block : {0, 32, 128}) {
            const size_t M = 4096, K = 4096;
            Tensor A = Make(g, M, K, fa, 0, block, kRandom),
                   B = Make(g, N, K, fb, 0, block, kRandom);
            std::vector<i128> dots;
            detail::ComputeDots(A, B, dots);
            const double t = Best([&] { detail::ComputeDots(A, B, dots); }, 5);
            std::println("{:8} {:7} {:5} {:5} {:5} {:6} {:9.2f} {:9.1f}  {}",
                         Name(fa), Name(fb), M, N, K, block, t * 1e3,
                         2.0 * double(M) * double(N) * double(K) / t / 1e9,
                         detail::PathName(detail::SelectPath(A, B)));
          }
  }
  if (mode == "all" || mode == "skinny") {
    std::println("skinny shapes (split-K), threads: {}", UsedThreads());
    for (auto [M, N, K] : {std::tuple<size_t, size_t, size_t>{64, 1, 16384},
                           {64, 16, 16384},
                           {16, 4, 65536}})
      for (const Format fa : {Format::kMF4Q, Format::kMF8Q})
        for (const Format fb : {Format::kMF6U, Format::kMF8Q})
          for (const int block : {0, 32}) {
            Tensor A = Make(g, M, K, fa, 0, block, kRandom),
                   B = Make(g, N, K, fb, 0, block, kRandom);
            std::vector<i128> dots;
            detail::ComputeDots(A, B, dots);
            const double t = Best([&] { detail::ComputeDots(A, B, dots); }, 10);
            std::println(
                "{:8} {:7} M={:<4} N={:<3} K={:<6} block {:3} {:8.3f} ms "
                "{:8.1f} GOP/s {:6.1f} GB/s  {}",
                Name(fa), Name(fb), M, N, K, block, t * 1e3,
                2.0 * double(M) * double(N) * double(K) / t / 1e9,
                double(A.StorageBytes()) / t / 1e9,
                detail::PathName(detail::SelectPath(A, B)));
          }
  }
}
