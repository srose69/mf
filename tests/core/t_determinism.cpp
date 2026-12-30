// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Integer sums are exact, so the result must not depend on the thread count,
// the K split or the kernel: the exact sums and the final gemm() output for
// seven thread counts, against the reference. Without OpenMP the thread count
// is fixed and only the comparison with the reference remains.
#include <array>
#include <print>

#include "common.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
int main() {
#ifdef _OPENMP
  const std::vector<int> threads = {1, 2, 3, 5, 7, 12, 20};
#else
  const std::vector<int> threads = {1};
  puts(
      "built without OpenMP: a single thread count, only the comparison with "
      "the reference is checked");
#endif
  struct Set {
    size_t M, N, K;
    Format fa, fb;
    int block;
  };
  std::vector<Set> sets;
  for (auto sh : {std::array<size_t, 3>{37, 1, 9000},
                  {37, 3, 9000},
                  {37, 16, 9000},
                  {300, 40, 2048},
                  {8, 20, 70000}})
    for (const Format fa : {Format::kMF4Q, Format::kMF6U, Format::kMF8Q})
      for (const Format fb : {Format::kMF6U, Format::kMF8Q})
        for (const int block : {0, 32, 256})
          sets.push_back({sh[0], sh[1], sh[2], fa, fb, block});
  // the operand sets in parallel; inside a set the thread count of the kernels
  // is set for every run (nested parallelism, support/harness.hpp)
  mf_test::Run(sets, 31, [&](const Set& sh, std::mt19937& g) {
    const Format fa = sh.fa, fb = sh.fb;
    const int block = sh.block;
    const Tensor A = Make(g, sh.M, sh.K, fa, 0, block, kRandom),
                 B = Make(g, sh.N, sh.K, fb, 0, block, kRandom);
    Options o;
    o.out = Format::kMF16Q;
    o.scale = PickOutScale(A, B, o.out, 1);
    std::vector<i128> first;
    Tensor y_first;
    for (const int t : threads) {
#ifdef _OPENMP
      omp_set_num_threads(t);
#endif
      std::vector<i128> d;
#if defined(__AVX2__)
      CHECK(detail::ComputeDots(A, B, d), "no integer path");
#else
      d = RefDots(A, B);  // without AVX2 every pair runs on the reference path
#endif
      const Tensor y = Gemm(A, B, o);
      if (first.empty()) {
        first = d;
        y_first = y;
      } else {
        CHECK(d == first,
              "threads=%d differs: %s x %s M=%zu N=%zu K=%zu block %d", t,
              Name(fa), Name(fb), sh.M, sh.N, sh.K, block);
        CHECK(Same(y, y_first),
              "threads=%d: gemm output differs: %s x %s M=%zu N=%zu K=%zu "
              "block %d",
              t, Name(fa), Name(fb), sh.M, sh.N, sh.K, block);
      }
    }
    const std::vector<i128> want = RefDots(A, B);
    CHECK(first == want, "differs from the reference: %s x %s", Name(fa),
          Name(fb));
    CHECK(Same(y_first, ref::Gemm(A, B, o)),
          "gemm output differs from the reference: %s x %s", Name(fa),
          Name(fb));
  });
  const size_t cases = sets.size();
  std::println(
      "determinism: {} operand sets x {} thread counts, {} ({} failures)",
      cases, threads.size(), mf_test::Fails() ? "FAILED" : "OK",
      mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
