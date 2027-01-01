// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// GPU benchmark: GEMV and GEMM on the exact dp4a paths. Run on one device:
// CUDA_VISIBLE_DEVICES=<id> ./bench_cuda Environment: MF_BLOCK (block size of
// the blocked cases) and MF_K (inner dimension) override the defaults.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mf/core/gemm.cuh"
#include "mf/core/quant.hpp"
using namespace mf::core;
using mf::core::cuda::DeviceTensor;

namespace {
Tensor RandomTensor(size_t r, size_t c, Format f, int block,
                    std::mt19937_64& g) {
  Tensor t(r, c, f, 0, block);
  uint8_t* p = t.Data();
  for (size_t i = 0; i + 8 <= t.StorageBytes(); i += 8) {
    const uint64_t v = g();
    std::memcpy(p + i, &v, 8);
  }
  const size_t used =
      c * size_t(t.Width());  // bits of a row that hold elements: the padding
                              // after them stays zero
  for (size_t i = 0; i < r; ++i) {
    uint8_t* row = t.Row(i);
    if (used % 8) row[used / 8] &= uint8_t((1u << (used % 8)) - 1);
    std::memset(row + (used + 7) / 8, 0, t.RowBytes() - (used + 7) / 8);
  }
  if (block)
    for (size_t i = 0; i < r * t.BlocksPerRow(); ++i)
      t.SetBscale(i / t.BlocksPerRow(), i % t.BlocksPerRow(),
                  uint16_t(0x2800 + g() % 0x1000));
  return t;
}
// The time of one call of f in milliseconds: the mean of `iters` calls after
// three warm-up calls.
template <class F>
double TimeMs(F f, int iters) {
  cudaEvent_t a = nullptr, b = nullptr;
  MF_CUDA_CHECK(cudaEventCreate(&a));
  MF_CUDA_CHECK(cudaEventCreate(&b));
  for (int i = 0; i < 3; ++i) f();
  MF_CUDA_CHECK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) f();
  MF_CUDA_CHECK(cudaEventRecord(b));
  MF_CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  MF_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  MF_CUDA_CHECK(cudaEventDestroy(a));
  MF_CUDA_CHECK(cudaEventDestroy(b));
  return double(ms) / iters;
}
// An integer of the environment, `fallback` if it is not set (read before any
// thread starts).
size_t EnvSize(const char* name, size_t fallback) {
  // Read before any thread starts.
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* v = std::getenv(
      name);  // NOLINT(concurrency-mt-unsafe): read before any thread starts
  if (v == nullptr || *v == '\0') return fallback;
  char* end = nullptr;
  const unsigned long long x = std::strtoull(v, &end, 10);
  return *end == '\0' ? size_t(x) : fallback;
}
// The device memory of the MF16 outputs of a product.
struct DeviceOut {
  uint16_t* ptr = nullptr;
  explicit DeviceOut(size_t count) {
    MF_CUDA_CHECK(cudaMalloc(&ptr, count * 2));
  }
  ~DeviceOut() { cudaFree(ptr); }
  DeviceOut(const DeviceOut&) = delete;
  DeviceOut& operator=(const DeviceOut&) = delete;
  DeviceOut(DeviceOut&&) = delete;
  DeviceOut& operator=(DeviceOut&&) = delete;
};
}  // namespace
int main() {
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp pr{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&pr, dev));
  int khz = 0, bus = 0;
  MF_CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev));
  MF_CUDA_CHECK(
      cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
  printf("device: %s, %d SMs, peak DRAM %.0f GB/s\n", pr.name,
         pr.multiProcessorCount, 2.0 * khz * 1e3 * (double(bus) / 8) / 1e9);
  std::mt19937_64 g(1);
  struct Shape {
    size_t M, K;
  };
  printf("\nGEMV  (x = MF8-Q)\n%-8s %6s %6s %5s %9s %9s %8s\n", "A", "M", "K",
         "block", "time us", "GB/s", "Gmac/s");
  for (const Shape s : {Shape{4096, 4096}, Shape{14336, 4096}})
    for (const Format fa :
         {Format::kMF4Q, Format::kMF6Q, Format::kMF8Q, Format::kMF6U})
      for (const int block : {0, 32}) {
        const Tensor A = RandomTensor(s.M, s.K, fa, block, g),
                     X = RandomTensor(1, s.K, Format::kMF8Q, block, g);
        const DeviceTensor dA(A), dX(X);
        const DeviceOut out(s.M);
        cuda::OutSpec o;
        o.kind = 0;
        o.dst = Format::kMF16Q;
        o.ptr = out.ptr;
        const double ms = TimeMs([&] { cuda::GemvOut(dA, dX, o); }, 50);
        const double bytes =
            double(A.StorageBytes()) + double(s.M * A.BlocksPerRow() * 2);
        printf("%-8s %6zu %6zu %5d %9.1f %9.1f %8.1f\n", Name(fa), s.M, s.K,
               block, ms * 1e3, bytes / ms / 1e6,
               double(s.M) * double(s.K) / ms / 1e6);
      }
  printf("\nGEMM  (B = MF8-Q, M = K = 4096)\n%-8s %5s %5s %9s %8s %8s\n", "A",
         "N", "block", "time us", "TOPS", "GB/s(A)");
  for (const size_t N : {size_t(16), size_t(128), size_t(512)})
    for (const Format fa :
         {Format::kMF4Q, Format::kMF6Q, Format::kMF8Q, Format::kMF6U})
      for (const int block : {0, 32}) {
        const size_t M = 4096, K = 4096;
        const Tensor A = RandomTensor(M, K, fa, block, g),
                     B = RandomTensor(N, K, Format::kMF8Q, block, g);
        const DeviceTensor dA(A), dB(B);
        const DeviceOut out(M * N);
        cuda::OutSpec o;
        o.kind = 0;
        o.dst = Format::kMF16Q;
        o.ptr = out.ptr;
        const double ms = TimeMs([&] { cuda::GemmOut(dA, dB, o); }, 10);
        printf("%-8s %5zu %5d %9.1f %8.2f %8.1f\n", Name(fa), N, block,
               ms * 1e3, 2.0 * double(M) * double(N) * double(K) / ms / 1e9,
               double(A.StorageBytes()) / ms / 1e6);
      }
  printf(
      "\nGEMM int8 pairs (A x B, M = K = 4096, no block)\n%-8s %-8s %5s %9s "
      "%8s\n",
      "A", "B", "N", "time us", "TOPS");
  const int blk =
      int(EnvSize("MF_BLOCK", 0));  // MF_BLOCK: block size, 0 = none
  const size_t M = 4096, K = EnvSize("MF_K", 4096);  // MF_K overrides K
  for (const size_t N : {size_t(16), size_t(128), size_t(512)})
    for (const auto& pair : std::vector<std::pair<Format, Format>>{
             {Format::kMF4Q, Format::kMF6U},
             {Format::kMF6U, Format::kMF6U},
             {Format::kMF4U, Format::kMF4Q},
             {Format::kMF6Q, Format::kMF6U},
             {Format::kMF6Q, Format::kMF6Q},
             {Format::kMF8Q, Format::kMF8U}}) {
      const Tensor A = RandomTensor(M, K, pair.first, blk, g),
                   B = RandomTensor(N, K, pair.second, blk, g);
      const DeviceTensor dA(A), dB(B);
      const DeviceOut out(M * N);
      cuda::OutSpec o;
      o.kind = 0;
      o.dst = Format::kMF16Q;
      o.ptr = out.ptr;
      const double ms = TimeMs([&] { cuda::GemmOut(dA, dB, o); }, 10);
      printf("%-8s %-8s %5zu %9.1f %8.2f\n", Name(pair.first),
             Name(pair.second), N, ms * 1e3,
             2.0 * double(M) * double(N) * double(K) / ms / 1e9);
    }
}
