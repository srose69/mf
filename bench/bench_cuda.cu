// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Speed of the CUDA kernels (exact accumulation, one rounding to MF16 codes)
// on random tensors: BSMF weights, or MF weights without blocks, against MF8-A
// or MF16-A activations (a scale byte per block of 32).
//
//   CUDA_VISIBLE_DEVICES=<id> bench_cuda [8|16] [A] [T] [mfw] [w=LIST]
//                                        [b=LIST] [n=LIST] [m=LIST]
//
//   8 or 16  the bits of the activation codes: MF8-A (default) or MF16-A.
//   A        the MF16-A output (a scale byte per block of 32 outputs) instead
//            of the static MF16 output.
//   T        the GEMM tile at every number of activation rows (no GEMV
//            kernels), the only kernel of the MF weights.
//   mfw      the MF weights without blocks (widths 4, 6, 8 and 16, b= is not
//            used) instead of BSMF.
//   w=, b=   only these widths and blocks of the weights, e.g. w=4,6 b=32, so
//            that the formats a change did not touch are not measured again.
//   n=, m=   only these numbers of activation rows and of weight rows.
//
// Every list is comma separated; a key that is absent keeps its full list.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "mf/cuda.hpp"
#include "support/random.hpp"

using namespace mf;

namespace {

constexpr size_t kReductionLength = 4096;  // K of every product.
constexpr int kTimings = 7;               // Timings of a case; the best counts.
constexpr double kTimingSeconds = 25e-3;  // Duration of one timing.

struct Options {
  bool mf16a_output = false;
  bool tile_only = false;
  bool mfw = false;
  int act_bits = 8;
  std::vector<size_t> widths = {4, 6, 8};
  std::vector<size_t> blocks = {8, 16, 32};
  std::vector<size_t> tokens = {1, 2, 4, 8, 16, 32, 64, 512};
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
    } else if (std::strcmp(a, "T") == 0) {
      options.tile_only = true;
    } else if (std::strcmp(a, "mfw") == 0) {
      options.mfw = true;
      options.widths = {4, 6, 8, 16};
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
          "usage: bench_cuda [8|16] [A] [T] [mfw] [w=LIST] [b=LIST] "
          "[n=LIST] [m=LIST]\n");
      // The options are read before any thread starts.
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      std::exit(2);
    }
  }
  return options;
}

void PrintHeader(const Options& options) {
  int device = 0, clock_khz = 0, bus_bits = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  MF_CUDA_CHECK(
      cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
  MF_CUDA_CHECK(cudaDeviceGetAttribute(
      &bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  std::printf("device: %s, %d SMs, peak DRAM %.0f GB/s\n", properties.name,
              properties.multiProcessorCount,
              2.0 * clock_khz * 1e3 * (double(bus_bits) / 8) / 1e9);
  std::printf("output: %s, activations: %s\n",
              options.mf16a_output ? "MF16-A" : "MF16 static",
              options.act_bits == 16 ? "MF16-A" : "MF8-A");
  std::printf("%-10s %6s %6s %6s %9s %10s %9s\n", "scheme", "M", "N", "K", "us",
              "GB/s (A)", "Gop/s");
}

// Returns the seconds per product of `reps` launches between two events.
template <class Weights>
double TimeLaunches(const Weights& weights, const cuda::DeviceActs& acts,
                    cuda::DeviceResult& result, const cuda::Options& options,
                    cudaEvent_t start, cudaEvent_t stop, int reps) {
  MF_CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < reps; ++i) cuda::Gemm(weights, acts, 0, result, options);
  MF_CUDA_CHECK(cudaEventRecord(stop));
  MF_CUDA_CHECK(cudaEventSynchronize(stop));
  float milliseconds = 0;
  MF_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  return double(milliseconds) * 1e-3 / reps;
}

// Returns the fastest of kTimings timings of about kTimingSeconds: a GPU shared
// with other work slows single ones.
template <class Weights>
double BestTime(const Weights& weights, const cuda::DeviceActs& acts,
                cuda::DeviceResult& result, const cuda::Options& options,
                cudaEvent_t start, cudaEvent_t stop) {
  TimeLaunches(weights, acts, result, options, start, stop, 3);
  const double once =
      TimeLaunches(weights, acts, result, options, start, stop, 3);
  const int reps = std::max(3, int(kTimingSeconds / once));
  double best = 1e30;
  for (int i = 0; i < kTimings; ++i) {
    best = std::min(
        best, TimeLaunches(weights, acts, result, options, start, stop, reps));
  }
  return best;
}

// Prints the line of the product of `weights` (`weight_bytes` bytes of them,
// named `scheme`) with every number of activation rows of the options.
template <class Weights>
void MeasureTokens(const Options& options, std::mt19937& generator,
                   const Weights& weights, double weight_bytes,
                   const char* scheme, size_t m, cudaEvent_t start,
                   cudaEvent_t stop) {
  const size_t k = kReductionLength;
  cuda::Options kernel_options;
  kernel_options.tile_only = options.tile_only;
  for (const size_t n : options.tokens) {
    auto bytes_x = RandomAct(generator, n, k, 0, false, options.act_bits);
    const ActView x = ParseAct(bytes_x.data(), bytes_x.size());
    const cuda::DeviceActs acts(x);
    cuda::DeviceResult result(
        weights, acts, options.mf16a_output ? Output::kMf16a : Output::kMf16);
    const double t =
        BestTime(weights, acts, result, kernel_options, start, stop);
    std::printf("%-10s %6zu %6zu %6zu %9.1f %10.1f %9.1f\n", scheme, m, n, k,
                t * 1e6, weight_bytes / t / 1e9,
                2.0 * double(m) * double(n) * double(k) / t / 1e9);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Options options = ParseOptions(argc, argv);
  PrintHeader(options);
  std::mt19937 generator(1);
  cudaEvent_t start = nullptr, stop = nullptr;
  MF_CUDA_CHECK(cudaEventCreate(&start));
  MF_CUDA_CHECK(cudaEventCreate(&stop));
  const size_t k = kReductionLength;
  for (const size_t m : options.rows) {
    for (const size_t w : options.widths) {
      if (options.mfw) {
        auto bytes_a = RandomMfw(generator, m, k, int(w));
        const MfwView a = ParseMfw(bytes_a.data(), bytes_a.size());
        const cuda::DeviceMfw weights(a);
        const std::string scheme = "MF" + std::to_string(w);
        MeasureTokens(options, generator, weights,
                      double(a.geometry.PayloadBytes()), scheme.c_str(), m,
                      start, stop);
        continue;
      }
      for (const size_t b : options.blocks) {
        if (w != 4 && b == 8) continue;  // BSMF6 and BSMF8 have no blocks of 8.
        auto bytes_a = RandomTensor(generator, m, k, int(w), int(b));
        const BsmfView a = ParseBsmf(bytes_a.data(), bytes_a.size());
        const cuda::DeviceWeights weights(a);
        const std::string scheme =
            "BSMF" + std::to_string(w) + " b" + std::to_string(b);
        MeasureTokens(options, generator, weights,
                      double(a.geometry.PayloadBytes()), scheme.c_str(), m,
                      start, stop);
      }
    }
  }
}
