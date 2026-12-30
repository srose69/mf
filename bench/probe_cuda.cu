// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The probe of the CUDA kernels: runs one product on random tensors and
// prints one JSON line, for the helpers of helpers/cuda (movementcheck.py,
// utilcheck.py), or measures the ceilings of the GPU in the machine.
//
//   probe_cuda --w 4 --b 16 --x 8 --out a --m 14336 --n 8 --k 4096
//              [--reps 30] [--tile-only] [--rows-per-warp R]
//              [--profile u|q] [--mfw]
//   probe_cuda --calibrate dram|dp4a
//
// --mfw runs the MF weights without blocks (width 4, 6, 8 or 16, --b is not
// used) instead of BSMF; only the GEMM tile reads them.
//
// Times are those of the kernels alone, from CUDA events. "cold" flushes the
// L2 cache by writing a buffer of four times its size before every run, so
// that the weights come from DRAM; "warm" runs the product again at once.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mf/cuda.hpp"
#include "support/random.hpp"

namespace {

struct Options {
  int width = 4, block = 16, act_bits = 8;
  bool mf16a_out = false, tile_only = false, once = false, profile_q = false;
  bool mfw = false;
  size_t m = 14336, n = 1, k = 4096;
  int reps = 30, rows_per_warp = 0;
  std::string calibrate;
};

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "probe_cuda: %s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--w")
      o.width = std::atoi(next());
    else if (a == "--b")
      o.block = std::atoi(next());
    else if (a == "--x")
      o.act_bits = std::atoi(next());
    else if (a == "--out")
      o.mf16a_out = next()[0] == 'a';
    else if (a == "--m")
      o.m = std::strtoull(next(), nullptr, 10);
    else if (a == "--n")
      o.n = std::strtoull(next(), nullptr, 10);
    else if (a == "--k")
      o.k = std::strtoull(next(), nullptr, 10);
    else if (a == "--reps")
      o.reps = std::atoi(next());
    else if (a == "--rows-per-warp")
      o.rows_per_warp = std::atoi(next());
    else if (a == "--tile-only")
      o.tile_only = true;
    else if (a == "--profile")
      o.profile_q = next()[0] == 'q';
    else if (a == "--mfw")
      o.mfw = true;
    else if (a == "--once")
      o.once = true;  // One cold run, for the profiler.
    else if (a == "--calibrate")
      o.calibrate = next();
    else {
      std::fprintf(stderr, "probe_cuda: unknown option %s\n", a.c_str());
      std::exit(2);
    }
  }
  return o;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Streams `bytes` bytes with 16-byte loads, one sum per thread.
__global__ void StreamRead(const uint4* data, size_t count, unsigned* sink) {
  unsigned sum = 0;
  const size_t stride = size_t{gridDim.x} * blockDim.x;
  for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const uint4 v = __ldg(data + i);
    sum ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (sum == 0x12345678u) sink[0] = sum;
}

// Runs independent dp4a chains: the integer dot-product rate of the SM.
__global__ void PeakDp4a(int iterations, int* sink) {
  int acc[8] = {};
  unsigned a = threadIdx.x * 2654435761u, b = blockIdx.x + 0x01010101u;
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      acc[c] = __dp4a(static_cast<int>(a + c), static_cast<int>(b), acc[c]);
    }
  }
  int total = 0;
#pragma unroll
  for (int c = 0; c < 8; ++c) total += acc[c];
  if (total == 0x7fffffff) sink[0] = total;
}

void Calibrate(const std::string& what) {
  cudaEvent_t e0, e1;
  MF_CUDA_CHECK(cudaEventCreate(&e0));
  MF_CUDA_CHECK(cudaEventCreate(&e1));
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  void* sink = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&sink, 64));
  double best = 0;
  if (what == "dram") {
    const size_t bytes = size_t{1} << 29;
    uint4* data = nullptr;
    MF_CUDA_CHECK(cudaMalloc(&data, bytes));
    MF_CUDA_CHECK(cudaMemset(data, 1, bytes));
    for (int rep = 0; rep < 8; ++rep) {
      MF_CUDA_CHECK(cudaEventRecord(e0));
      StreamRead<<<prop.multiProcessorCount * 16, 256>>>(
          data, bytes / 16, static_cast<unsigned*>(sink));
      MF_CUDA_CHECK(cudaEventRecord(e1));
      MF_CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      MF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      best = std::max(best, double(bytes) / (ms * 1e-3) / 1e9);
    }
    std::printf("{\"device\":\"%s\",\"dram_gbs\":%.2f}\n", prop.name, best);
  } else {
    const int iterations = 1 << 16, threads = 1024;
    const int blocks = prop.multiProcessorCount * 2;
    for (int rep = 0; rep < 5; ++rep) {
      MF_CUDA_CHECK(cudaEventRecord(e0));
      PeakDp4a<<<blocks, threads>>>(iterations, static_cast<int*>(sink));
      MF_CUDA_CHECK(cudaEventRecord(e1));
      MF_CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      MF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      const double ops = double(blocks) * threads * iterations * 8 * 8;
      best = std::max(best, ops / (ms * 1e-3) / 1e12);
    }
    std::printf("{\"device\":\"%s\",\"dp4a_tops\":%.3f}\n", prop.name, best);
  }
}

// Measures the product of the weights `dw` (`weight_bytes` bytes of them) with
// the activations `x` and prints the line of the result.
template <class Weights>
void Measure(const Options& o, const cudaDeviceProp& prop, const Weights& dw,
             double weight_bytes, const mf::ActView& x) {
  const mf::cuda::DeviceActs dx(x);
  mf::cuda::DeviceResult dy(
      dw, dx, o.mf16a_out ? mf::Output::kMf16a : mf::Output::kMf16);
  mf::cuda::Options opt;
  opt.tile_only = o.tile_only;
  opt.rows_per_warp = o.rows_per_warp;
  const size_t flush_bytes = static_cast<size_t>(prop.l2CacheSize) * 4;
  void* flush = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&flush, flush_bytes));
  cudaEvent_t e0, e1;
  MF_CUDA_CHECK(cudaEventCreate(&e0));
  MF_CUDA_CHECK(cudaEventCreate(&e1));
  auto run = [&](bool cold) {
    if (cold) MF_CUDA_CHECK(cudaMemset(flush, 3, flush_bytes));
    MF_CUDA_CHECK(cudaEventRecord(e0));
    mf::cuda::Gemm(dw, dx, 0, dy, opt);
    MF_CUDA_CHECK(cudaEventRecord(e1));
    MF_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    MF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return double(ms) * 1e3;
  };
  std::vector<double> cold, warm;
  if (o.once) {
#ifdef MF_PROBE_COUNT
    MF_CUDA_CHECK(cudaMemset(mf::cuda::ProbeCounters(), 0, 16));
#endif
    cold.push_back(run(true));
    warm.push_back(cold[0]);
#ifdef MF_PROBE_COUNT
    unsigned long long counted[2] = {};
    MF_CUDA_CHECK(cudaMemcpy(counted, mf::cuda::ProbeCounters(), 16,
                             cudaMemcpyDeviceToHost));
    std::printf("{\"loaded_bytes\":%llu,\"load_calls\":%llu}\n", counted[0],
                counted[1]);
#endif
  } else {
    for (int i = 0; i < 3; ++i) run(false);
    for (int i = 0; i < o.reps; ++i) cold.push_back(run(true));
    for (int i = 0; i < o.reps; ++i) warm.push_back(run(false));
  }
  const size_t planes = o.act_bits == 16 ? 3 : 2;
  const double act_bytes = double(planes) * o.n * o.k + o.n * ((o.k + 31) / 32);
  const double out_bytes =
      o.mf16a_out ? double(dy.Ystride()) * 2 * o.n + double(dy.Sstride()) * o.n
                  : double(o.m) * o.n * 2;
  std::printf(
      "{\"device\":\"%s\",\"w\":%d,\"b\":%d,\"x\":%d,\"out\":\"%s\","
      "\"m\":%zu,\"n\":%zu,\"k\":%zu,\"weight_bytes\":%.0f,"
      "\"act_bytes\":%.0f,\"out_bytes\":%.0f,\"cold_min_us\":%.2f,"
      "\"cold_med_us\":%.2f,\"warm_min_us\":%.2f,\"warm_med_us\":%.2f}\n",
      prop.name, o.width, o.block, o.act_bits, o.mf16a_out ? "mf16a" : "mf16",
      o.m, o.n, o.k, weight_bytes, act_bytes, out_bytes,
      *std::min_element(cold.begin(), cold.end()), Median(cold),
      *std::min_element(warm.begin(), warm.end()), Median(warm));
}

}  // namespace

int main(int argc, char** argv) {
  const Options o = Parse(argc, argv);
  if (!o.calibrate.empty()) {
    Calibrate(o.calibrate);
    return 0;
  }
  std::mt19937 g(1);
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  auto acts = RandomAct(g, o.n, o.k, 0, false, o.act_bits);
  const mf::ActView x = mf::ParseAct(acts.data(), acts.size());
  if (o.mfw) {
    const std::vector<int32_t> steps = o.profile_q
                                           ? RandomMfwSteps(g, o.width, false)
                                           : std::vector<int32_t>{};
    auto weights = RandomMfw(g, o.m, o.k, o.width, 0, mf::Layout::kLane,
                             o.profile_q ? steps.data() : nullptr);
    const mf::MfwView a = mf::ParseMfw(weights.data(), weights.size());
    const mf::cuda::DeviceMfw dw(a);
    Measure(o, prop, dw, double(a.geometry.PayloadBytes()), x);
  } else {
    const std::vector<uint8_t> steps =
        o.profile_q ? RandomSteps(g, o.width, false) : std::vector<uint8_t>{};
    auto weights =
        RandomTensor(g, o.m, o.k, o.width, o.block, false, mf::Layout::kLane,
                     o.profile_q ? steps.data() : nullptr);
    const mf::BsmfView a = mf::ParseBsmf(weights.data(), weights.size());
    const mf::cuda::DeviceWeights dw(a);
    Measure(o, prop, dw, double(a.geometry.PayloadBytes()), x);
  }
  return 0;
}
