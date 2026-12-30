// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The parallel runner of the tests. A test lists its cases first (cheap
// descriptions) and runs them with mf_test::Run: every case gets its own random
// generator, seeded from the seed of the test and the index of the case, so a
// case sees the same data on every number of threads; the cases run on all
// threads of the machine (MF_TEST_THREADS overrides), the kernels inside a case
// on MF_TEST_INNER threads (2 by default, so the thread partitions of the
// kernels are exercised too). Failures are counted and the first ones printed,
// one line at a time.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace mf_test {
inline std::atomic<long>& Cases() {
  static std::atomic<long> n{0};
  return n;
}
inline std::atomic<long>& Fails() {
  static std::atomic<long> n{0};
  return n;
}
inline std::mutex& OutMutex() {
  static std::mutex m;
  return m;
}
// The compiler checks the printf-style messages of the failures at every call.
#define MF_TEST_PRINTF(fmt, args) __attribute__((format(printf, fmt, args)))
// One line "FAIL <where><message>" (the output of all threads is serialized);
// the results of the output calls are not needed.
MF_TEST_PRINTF(2, 0)
inline void PrintFailure(const char* where, const char* fmt, std::va_list ap) {
  const std::lock_guard<std::mutex> lock(OutMutex());
  static_cast<void>(std::printf("FAIL %s", where));
  static_cast<void>(std::vprintf(fmt, ap));
  static_cast<void>(std::puts(""));
  static_cast<void>(std::fflush(stdout));
}
// Counts a failure and prints it if it is one of the first 20.
MF_TEST_PRINTF(1, 2) inline void Fail(const char* fmt, ...) {
  if (++Fails() > 20) return;
  std::va_list ap;
  va_start(ap, fmt);
  PrintFailure("", fmt, ap);
  va_end(ap);
}
// The same with the place of the check in front of the message.
MF_TEST_PRINTF(3, 4)
inline void FailAt(const char* file, int line, const char* fmt, ...) {
  if (++Fails() > 20) return;
  const std::string where =
      std::string(file) + ":" + std::to_string(line) + " ";
  std::va_list ap;
  va_start(ap, fmt);
  PrintFailure(where.c_str(), fmt, ap);
  va_end(ap);
}
// CHECK(condition, printf-style message): a false condition is a failure,
// printed with the place of the check.
#define CHECK(c, ...)                                                   \
  do {                                                                  \
    const bool mf_check_ok = (c);                                       \
    if (!mf_check_ok) mf_test::FailAt(__FILE__, __LINE__, __VA_ARGS__); \
  } while (0)
// Counts a case; a false `ok` is a failure with the message.
#define MF_EXPECT(ok, ...)                         \
  do {                                             \
    ++mf_test::Cases();                            \
    const bool mf_expect_ok = (ok);                \
    if (!mf_expect_ok) mf_test::Fail(__VA_ARGS__); \
  } while (0)
// An integer of the environment (the tests read it before their threads start).
inline int EnvInt(const char* name, int fallback) {
  const char* v = std::getenv(
      name);  // NOLINT(concurrency-mt-unsafe): read before the threads start
  if (v == nullptr || *v == '\0') return fallback;
  char* end = nullptr;
  const long x = std::strtol(v, &end, 10);
  return *end == '\0' ? int(x) : fallback;
}
// The next value of the generator as uint32_t: std::mt19937 yields 32-bit
// values, but its result_type is 64 bits wide on LP64.
inline uint32_t Draw(std::mt19937& g) { return uint32_t(g()); }
// The generator of case i of a test with the given seed (splitmix64 of both:
// neighbouring cases get unrelated streams).
inline std::mt19937 Rng(uint64_t seed, size_t i) {
  uint64_t z = seed * 0x9E3779B97F4A7C15ull + uint64_t(i) + 1;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return std::mt19937(uint32_t(z ^ (z >> 31)));
}
// Runs f(case, generator) for every case, in parallel; the largest cases should
// come first (they are taken in order).
template <class Case, class F>
void Run(const std::vector<Case>& list, uint64_t seed, const F& f) {
#ifdef _OPENMP
  const int inner = EnvInt("MF_TEST_INNER", 2),
            outer =
                EnvInt("MF_TEST_THREADS",
                       std::max(1, omp_get_num_procs() / std::max(1, inner)));
  omp_set_max_active_levels(2);
#pragma omp parallel num_threads(outer)
  {
    omp_set_num_threads(inner);
#pragma omp for schedule(dynamic, 1)
    for (size_t i = 0; i < list.size(); ++i) {
      std::mt19937 g = Rng(seed, i);
      f(list[i], g);
    }  // NOLINT(misc-const-correctness): f takes std::mt19937&, a const g does
       // not compile
  }
#else
  for (size_t i = 0; i < list.size(); ++i) {
    std::mt19937 g = Rng(seed, i);
    f(list[i], g);
  }  // NOLINT(misc-const-correctness): f takes std::mt19937&, a const g does
     // not compile
#endif
}
// The summary line of a test and its exit code.
inline int Report(const char* name) {
  std::printf("%s: %ld cases, %s (%ld failures)\n", name, Cases().load(),
              Fails() ? "FAILED" : "OK",
              Fails().load());  // NOLINT(modernize-use-std-print): shared with
                                // the CUDA tests, which nvcc 12.0 compiles with
                                // a GCC 12 host (no <print>)
  return Fails() != 0;
}
}  // namespace mf_test
