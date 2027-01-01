// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Speed of the CPU kernels (exact accumulation, one rounding to an MF16 code)
// on random valid tensors: GEMV and GEMM of BSMF weights, or of MF weights
// without blocks, against MF8-A or MF16-A activations.
//
//   bench_cpu [8|16] [A] [Q] [mfw] [w=LIST] [b=LIST] [n=LIST] [m=LIST]
//
//   8 or 16  the bits of the activation codes: MF8-A (default) or MF16-A.
//   A        the MF16-A output (a scale byte per block of 32 outputs) instead
//            of the static MF16 output.
//   Q        weights of profile Q with a random step table, instead of U.
//   mfw      MF weights without blocks (the widths 4, 6, 8 and 16) instead of
//            BSMF; b= does not apply.
//   w=, b=   only these widths and blocks of the weights, e.g. w=4,6 b=32.
//   n=, m=   only these numbers of activation rows and of weight rows.
//
// Every list is comma separated; a key that is absent keeps its full list.
// OMP_NUM_THREADS selects the thread count.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <print>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "mf/gemm.hpp"
#include "support/random.hpp"

using namespace mf;

namespace {

constexpr size_t kReductionLength = 4096;  // K of every product.

struct Options {
  bool mf16a_output = false;
  bool profile_q = false;
  bool mfw = false;
  int act_bits = 8;
  std::vector<size_t> widths = {4, 6, 8, 16};
  std::vector<size_t> blocks = {8, 16, 32};
  std::vector<size_t> tokens = {1, 2, 4, 8, 16, 64, 512};
  std::vector<size_t> rows = {4096, 14336};
};

// Returns the numbers of a comma separated list, "4,6,8" -> {4, 6, 8}.
std::vector<size_t> ParseList(const char* text) {
  std::vector<size_t> numbers;
  for (const char* p = text; *p != '\0';) {
    char* end = nullptr;
    numbers.push_back(std::strtoull(p, &end, 10));
    if (end == p) break;
    p = *end == ',' ? end + 1 : end;
  }
  return numbers;
}

// Returns the options of the command line; a bad argument ends the program.
Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "A") == 0) {
      options.mf16a_output = true;
    } else if (std::strcmp(a, "Q") == 0) {
      options.profile_q = true;
    } else if (std::strcmp(a, "mfw") == 0) {
      options.mfw = true;
    } else if (std::strcmp(a, "8") == 0 || std::strcmp(a, "16") == 0) {
      options.act_bits = a[0] == '8' ? 8 : 16;
    } else if (std::strncmp(a, "w=", 2) == 0) {
      options.widths = ParseList(a + 2);
    } else if (std::strncmp(a, "b=", 2) == 0) {
      options.blocks = ParseList(a + 2);
    } else if (std::strncmp(a, "n=", 2) == 0) {
      options.tokens = ParseList(a + 2);
    } else if (std::strncmp(a, "m=", 2) == 0) {
      options.rows = ParseList(a + 2);
    } else {
      (void)std::fprintf(
          stderr,
          "usage: bench_cpu [8|16] [A] [Q] [mfw] [w=LIST] [b=LIST] "
          "[n=LIST] [m=LIST]\n");
      // The options are read before any thread starts.
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      std::exit(2);
    }
  }
  return options;
}

double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Returns the fastest of `reps` runs of `f`, in seconds.
template <class F>
double Best(F f, int reps) {
  double best = 1e30;
  for (int i = 0; i < reps; ++i) {
    const double start = Now();
    f();
    best = std::min(best, Now() - start);
  }
  return best;
}

// Returns the number of threads the kernels use (OMP_NUM_THREADS or all).
int UsedThreads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

bool Contains(const std::vector<size_t>& list, size_t value) {
  return std::find(list.begin(), list.end(), value) != list.end();
}

// Times the products of the weights `a` (random, width `w`, block `b`) with
// each number of tokens of `options` and prints a line for each.
void RunTokens(const Options& options, std::mt19937& g, const BsmfView& a,
               int w, int b) {
  const size_t m = a.rows, k = a.cols;
  for (const size_t n : options.tokens) {
    auto bytes = RandomAct(g, n, k, 0, false, options.act_bits);
    const ActView x = ParseAct(bytes.data(), bytes.size());
    std::vector<uint16_t> out(n * Mf16aYstride(m));
    std::vector<uint8_t> scale(n * Mf16aSstride(m));
    auto run = [&] {
      if (options.mf16a_output) {
        GemmMf16a(a, x, 0, out.data(), scale.data());
      } else {
        GemmMf16(a, x, 0, out.data());
      }
    };
    run();
    const double t = Best(run, n >= 64 ? 5 : 30);
    const double payload = static_cast<double>(a.geometry.PayloadBytes());
    std::println(
        "BSMF{} b{:<2} x {:5} {:6} {:6} {:6} {:6} {:9.3f} {:10.1f} "
        "{:9.1f}",
        w, b, options.act_bits == 16 ? "MF16A" : "MF8A", m, n, k, b, t * 1e3,
        payload / t / 1e9, 2.0 * double(m) * double(n) * double(k) / t / 1e9);
  }
}

// The same for the MF weights `a` without blocks (the block column is 0).
void RunTokensMfw(const Options& options, std::mt19937& g, const MfwView& a,
                  int w) {
  const size_t m = a.rows, k = a.cols;
  for (const size_t n : options.tokens) {
    auto bytes = RandomAct(g, n, k, 0, false, options.act_bits);
    const ActView x = ParseAct(bytes.data(), bytes.size());
    std::vector<uint16_t> codes(n * Mf16aYstride(m));
    std::vector<uint8_t> scales(n * Mf16aSstride(m));
    Out out;
    out.code = codes.data();
    out.mt = 1;
    out.E = MfwScales(a.exponent, x.Exponent(), 0);
    if (options.mf16a_output) {
      out.scale = scales.data();
      out.ystride = Mf16aYstride(m);
      out.sstride = Mf16aSstride(m);
    }
    auto run = [&] { GemmMfw(a, x, out); };
    run();
    const double t = Best(run, n >= 64 ? 5 : 30);
    const double payload = static_cast<double>(a.geometry.PayloadBytes());
    std::println(
        "MFW{:<2} x {:5}     {:6} {:6} {:6} {:6} {:9.3f} {:10.1f} {:9.1f}", w,
        options.act_bits == 16 ? "MF16A" : "MF8A", m, n, k, 0, t * 1e3,
        payload / t / 1e9, 2.0 * double(m) * double(n) * double(k) / t / 1e9);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Options options = ParseOptions(argc, argv);
  std::mt19937 g(1);
  std::println("threads: {}", UsedThreads());
  std::println("output: {}, activations: {}, weights: profile {}",
               options.mf16a_output ? "MF16-A" : "MF16 static",
               options.act_bits == 16 ? "MF16-A" : "MF8-A",
               options.profile_q ? "Q" : "U");
  std::println("{:14} {:>6} {:>6} {:>6} {:>6} {:>9} {:>10} {:>9}", "scheme",
               "M", "N", "K", "block", "ms", "GB/s (A)", "Gop/s");
  if (options.mfw) {
    for (const int w : {4, 6, 8, 16}) {
      if (!Contains(options.widths, size_t(w))) continue;
      for (const size_t m : options.rows) {
        const std::vector<int32_t> steps = options.profile_q
                                               ? RandomMfwSteps(g, w, false)
                                               : std::vector<int32_t>{};
        auto bytes = RandomMfw(g, m, kReductionLength, w, 0, Layout::kDword,
                               options.profile_q ? steps.data() : nullptr);
        RunTokensMfw(options, g, ParseMfw(bytes.data(), bytes.size()), w);
      }
    }
    return 0;
  }
  for (const int w : {4, 6, 8}) {
    for (const int b : {8, 16, 32}) {
      if ((w != 4 && b == 8) || !Contains(options.widths, size_t(w)) ||
          !Contains(options.blocks, size_t(b))) {
        continue;
      }
      for (const size_t m : options.rows) {
        const std::vector<uint8_t> steps = options.profile_q
                                               ? RandomSteps(g, w, false)
                                               : std::vector<uint8_t>{};
        auto bytes =
            RandomTensor(g, m, kReductionLength, w, b, false, Layout::kDword,
                         options.profile_q ? steps.data() : nullptr);
        RunTokens(options, g, ParseBsmf(bytes.data(), bytes.size()), w, b);
      }
    }
  }
}
