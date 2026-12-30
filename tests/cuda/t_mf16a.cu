// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The device versions of the MF16-A scale rule (Mf16aNeed) and of the division
// rounding (RoundMf16Div) against the host ones, on random values, on the
// boundaries of the scale rule and on the ties of the rounding; and the two
// int8 planes of every MF8 code (mf::cuda::SplitK). Run on one device:
// CUDA_VISIBLE_DEVICES=<id>.
#include <cstdio>
#include <random>
#include <vector>

#include "mf/cuda.hpp"
using namespace mf;
struct VecA {
  int64_t hi;
  uint64_t lo;
  int e;
  uint32_t mu;
};
__global__ void AUnitKernel(const VecA* v, size_t n, uint32_t* need,
                            uint16_t* code) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const i128 num = (i128(v[i].hi) << 64) | i128(v[i].lo);
  need[i] = Mf16aNeed((u128(uint64_t(v[i].hi)) << 64) | u128(v[i].lo), v[i].e);
  code[i] = RoundMf16Div(num, v[i].e, v[i].mu);
}
int main() {
  size_t fails = 0;
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  printf("device: %s\n", p.name);
  // the two int8 planes of every MF8 code: x0 + 2 x1 = K, both within int8
  {
    const Lut lut = MakeLut(8);
    bool ok = true;
    for (const auto k : lut.v) {
      int8_t x0 = 0, x1 = 0;
      cuda::SplitK(k, x0, x1);
      ok &= (x0 + 2 * x1 == k) && x0 >= -127 && x1 >= -127;
    }
    if (!ok) {
      ++fails;
      printf("FAIL plane split\n");
    } else
      printf("plane split: all 256 codes OK\n");
  }
  std::mt19937_64 g(11);
  std::vector<VecA> v;
  auto rnd = [&](int bits) {
    const u128 x = (u128(g()) << 64) | g();
    return bits >= 128 ? x : x & ((u128(1) << bits) - 1);
  };
  for (int i = 0; i < 1500000; ++i) {
    const int bits = 1 + int(g() % 106);
    u128 P = rnd(bits);
    if (g() & 1)
      P = u128(0) -
          P;  // the raw two's-complement bits go to both functions: half of the
              // values are huge and exercise saturation (byte 127); the
              // boundary loops below cover the real range
    v.push_back(VecA{int64_t(P >> 64), uint64_t(P), int(g() % 190) - 150,
                     8 + uint32_t(g() % 8)});
  }
  for (int e3 = -140; e3 <= 40; ++e3)
    for (int x = 0; x < 16; ++x)
      for (unsigned i = 0; i < 8;
           ++i) {  // the boundaries P 2^e3 = (8 + i) Kmax 2^x
        const u128 T = u128(kMf16Kmax) * (8 + i) << x;
        if (e3 > 0 && (T & ((u128(1) << e3) - 1))) continue;
        const u128 P = e3 <= 0 ? T << -e3 : T >> e3;
        if (BitLength(P) > 106) continue;
        for (int d = -2; d <= 2; ++d) {
          const u128 Q = P + u128(int64_t(d));
          v.push_back(VecA{int64_t(Q >> 64), uint64_t(Q), e3, 8 + i});
        }
      }
  for (uint32_t mu = 8; mu < 16; ++mu)
    for (int s = 1; s < 70; ++s)
      for (const uint32_t m :
           {0u, 1u, 100u, kMf16Knee - 1, kMf16Knee, kMf16Knee + 1,
            kMf16Knee + 2, kMf16Top - 1, kMf16Top, kMf16Top + 1})
        for (int d = -1; d <= 1; ++d) {  // ties of the division rounding
          const uint32_t ka = m + (m > kMf16Knee ? m - kMf16Knee : 0),
                         kb = m + 1 +
                              (m + 1 > kMf16Knee ? m + 1 - kMf16Knee : 0);
          const i128 Q = (i128(ka + kb) * mu << (s - 1)) + d;
          if (BitLength(u128(Q)) > 106) continue;
          v.push_back(VecA{int64_t(Q >> 64), uint64_t(Q), -s, mu});
          v.push_back(VecA{int64_t((-Q) >> 64), uint64_t(-Q), -s, mu});
        }
  VecA* dv;
  uint32_t* dn;
  uint16_t* dc;
  MF_CUDA_CHECK(cudaMalloc(&dv, v.size() * sizeof(VecA)));
  MF_CUDA_CHECK(cudaMalloc(&dn, v.size() * 4));
  MF_CUDA_CHECK(cudaMalloc(&dc, v.size() * 2));
  MF_CUDA_CHECK(cudaMemcpy(dv, v.data(), v.size() * sizeof(VecA),
                           cudaMemcpyHostToDevice));
  AUnitKernel<<<unsigned((v.size() + 255) / 256), 256>>>(dv, v.size(), dn, dc);
  MF_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint32_t> hn(v.size());
  std::vector<uint16_t> hc(v.size());
  MF_CUDA_CHECK(
      cudaMemcpy(hn.data(), dn, v.size() * 4, cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(
      cudaMemcpy(hc.data(), dc, v.size() * 2, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    const i128 num = (i128(v[i].hi) << 64) | i128(v[i].lo);
    const uint32_t wn =
        Mf16aNeed((u128(uint64_t(v[i].hi)) << 64) | u128(v[i].lo), v[i].e);
    const uint16_t wc = RoundMf16Div(num, v[i].e, v[i].mu);
    if (hn[i] != wn || hc[i] != wc) {
      if (++bad < 5)
        printf(
            "FAIL device MF16-A helpers: value %zu (need %u/%u, code %u/%u)\n",
            i, hn[i], wn, hc[i], wc);
    }
  }
  if (bad) ++fails;
  printf("device MF16-A helpers: %zu values, %s\n", v.size(),
         bad ? "FAILED" : "OK");
  cudaFree(dv);
  cudaFree(dn);
  cudaFree(dc);
  return fails != 0;
}
