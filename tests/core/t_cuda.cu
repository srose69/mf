// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// GPU vs reference: bit-exact comparison with mf::core::ref::Gemm / GemmFloat.
// Any argument: quick run (one format pair). The cases run in parallel host
// threads (support/harness.hpp).
#include <array>
#include <cstdio>
#include <random>
#include <vector>

#include "mf/core/gemm.cuh"
#include "mf/core/gemm.hpp"
#include "mf/core/quant.hpp"
#include "support/harness.hpp"
using namespace mf::core;
using mf::core::cuda::DeviceTensor;
using mf_test::Draw;

namespace {
const Format kQuFormats[] = {Format::kMF4Q,  Format::kMF4U, Format::kMF6Q,
                             Format::kMF6U,  Format::kMF8Q, Format::kMF8U,
                             Format::kMF16Q, Format::kMF16U};
using Sizes = std::initializer_list<size_t>;

// Random tensor; mode 0: random codes, 1: extreme codes (max magnitude), 2:
// zeros with random signs, 3: sparse
Tensor Make(std::mt19937& g, size_t r, size_t c, Format f, int scale, int block,
            int mode) {
  Tensor t(r, c, f, scale, block);
  const uint32_t lim = 1u << BitsOf(f), sign = lim >> 1;
  for (size_t i = 0; i < t.Size(); ++i) {
    uint32_t code;
    switch (mode) {
      case 1:
        code = (sign - 1) | ((g() & 1) ? sign : 0);
        break;
      case 2:
        code = (g() & 1) ? sign : 0;
        break;
      case 3:
        code = (g() % 8 == 0) ? Draw(g) % lim : ((g() & 1) ? sign : 0);
        break;
      default:
        code = Draw(g) % lim;
    }
    t.Set(i, code);
  }
  if (block)
    for (size_t i = 0; i < r * t.BlocksPerRow(); ++i) {
      uint32_t code = mode == 1   ? 0x7FFF
                      : mode == 2 ? (g() & 1) * 0x8000u
                                  : Draw(g) % 65536;
      if (mode == 0 && (g() & 3))
        code &= 0x7FFF;  // mostly positive scales, some negative
      t.SetBscale(i / t.BlocksPerRow(), i % t.BlocksPerRow(), uint16_t(code));
    }
  return t;
}
bool Same(const Tensor& a, const Tensor& b) {
  if (a.Size() != b.Size() || a.flags != b.flags) return false;
  for (size_t i = 0; i < a.Size(); ++i)
    if (a.Get(i) != b.Get(i)) return false;
  // padding must stay zero in the packed output
  return std::memcmp(a.Data(), b.Data(), a.StorageBytes()) == 0;
}

struct Case {
  Format fa, fb;
  size_t M, N, K;
  int block, mode;
  Format dst;
  int osc;
  bool check_float;
};
void RunCase(const Case& c, std::mt19937& g) {
  const Format fa = c.fa, fb = c.fb, dst = c.dst;
  const size_t M = c.M, N = c.N, K = c.K;
  const int block = c.block, mode = c.mode, osc = c.osc;
  const int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
  const Tensor A = Make(g, M, K, fa, sa, block, mode),
               B = Make(g, N, K, fb, sb, block, mode == 3 ? 0 : mode);
  const DeviceTensor dA(A), dB(B);
  Options o;
  o.out = dst;
  o.scale = osc;
  o.beta = Scalar(0);
  const Tensor want = ref::Gemm(A, B, o, nullptr);
  const Tensor got = N == 1 && (g() & 1) ? cuda::Gemv(dA, dB, dst, osc)
                                         : cuda::Gemm(dA, dB, dst, osc);
  ++mf_test::Cases();
  CHECK(Same(got, want),
        "MF out %s x %s M=%zu N=%zu K=%zu block=%d mode=%d dst=%s flags %u/%u",
        Name(fa), Name(fb), M, N, K, block, mode, Name(dst), got.flags,
        want.flags);
  if (c.check_float)
    for (const Source s : {Source::kFP32, Source::kFP16, Source::kBF16}) {
      std::vector<uint32_t> w(M * N);
      ref::GemmFloat(A, B, s, w.data());
      const auto r = cuda::GemmFloat(dA, dB, s);
      bool ok = r.size() == w.size();
      size_t bad = 0;
      for (size_t i = 0; ok && i < w.size(); ++i)
        if (r[i] != (s == Source::kFP32 ? w[i] : (w[i] & 0xffff))) {
          ok = false;
          bad = i;
        }
      CHECK(ok,
            "float out %d %s x %s M=%zu N=%zu K=%zu block=%d mode=%d first bad "
            "%zu",
            int(s), Name(fa), Name(fb), M, N, K, block, mode, bad);
      ++mf_test::Cases();
    }
}

void CheckScratchDevicesAndStreams(int first) {
  std::mt19937 g(93);
  const Tensor a = Make(g, 130, 512, Format::kMF8U, 0, 0, 0),
               b = Make(g, 65, 512, Format::kMF4U, 0, 0, 0),
               c = Make(g, 65, 512, Format::kMF4U, 0, 0, 0);
  const DeviceTensor da(a), db(b), dc(c);
  std::vector<i128> want_b, want_c;
  GemmSums(a, b, want_b);
  GemmSums(a, c, want_c);
  const size_t bytes = want_b.size() * sizeof(i128);
  i128 *out_b = nullptr, *out_c = nullptr;
  cudaStream_t sb = nullptr, sc = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&out_b, bytes));
  MF_CUDA_CHECK(cudaMalloc(&out_c, bytes));
  MF_CUDA_CHECK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
  MF_CUDA_CHECK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking));
  cuda::GemmSums(da, db, out_b, sb);
  cuda::GemmSums(da, dc, out_c, sc);
  MF_CUDA_CHECK(cudaStreamDestroy(sb));
  MF_CUDA_CHECK(cudaStreamDestroy(sc));
  cuda::TrimScratch();
  std::vector<i128> got_b(want_b.size()), got_c(want_c.size());
  MF_CUDA_CHECK(cudaMemcpy(got_b.data(), out_b, bytes, cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(cudaMemcpy(got_c.data(), out_c, bytes, cudaMemcpyDeviceToHost));
  MF_EXPECT(got_b == want_b && got_c == want_c, "core scratch on two streams");
  MF_CUDA_CHECK(cudaFree(out_b));
  MF_CUDA_CHECK(cudaFree(out_c));

  int devices = 0;
  MF_CUDA_CHECK(cudaGetDeviceCount(&devices));
  if (devices < 2) return;
  const Tensor want = ref::Gemm(a, b);
  MF_EXPECT(Same(cuda::Gemm(da, db), want), "first device before switching");
  MF_CUDA_CHECK(cudaSetDevice(first == 0 ? 1 : 0));
  const DeviceTensor other_a(a), other_b(b);
  MF_EXPECT(Same(cuda::Gemm(other_a, other_b), want),
            "core scratch on second device");
  bool rejected = false;
  try {
    cuda::GemmOut(da, db, {});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  MF_EXPECT(rejected,
            "core operands on the wrong GPU are rejected before launch");
  cuda::TrimScratch();
  MF_CUDA_CHECK(cudaSetDevice(first));
  MF_EXPECT(Same(cuda::Gemm(da, db), want),
            "first device after switching back");
}
}  // namespace

int main(int argc, char** /*argv*/) {
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp pr{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&pr, dev));
  printf("device: %s\n", pr.name);
  CheckScratchDevicesAndStreams(dev);
  const bool quick = argc > 1;
  std::mt19937 g(2026);
  std::vector<Case> list;
  auto run_case = [&](Format fa, Format fb, size_t M, size_t N, size_t K,
                      int block, int mode, Format dst, int osc,
                      bool check_float) {
    list.push_back({fa, fb, M, N, K, block, mode, dst, osc, check_float});
  };
  // 1. all pairs of Q/U formats, unblocked and blocked, several shapes and data
  // modes
  for (const Format fa : kQuFormats)
    for (const Format fb : kQuFormats) {
      const bool wide = BitsOf(fa) == 16 || BitsOf(fb) == 16;
      for (const int block : {0, 32, 64})
        for (const int mode : {0, 1, 2, 3}) {
          for (const auto& shape :
               std::vector<std::array<size_t, 3>>{{37, 1, 96},
                                                  {33, 5, 160},
                                                  {70, 19, 128},
                                                  {17, 8, 32},
                                                  {41, 40, 96}}) {
            if (wide && shape[0] * shape[1] * shape[2] > 300000) continue;
            size_t K = shape[2];
            if (block && K % size_t(block))
              K = (K / size_t(block) + 1) * size_t(block);
            const Format dst = Format((g() % 8));
            run_case(fa, fb, shape[0], shape[1], K, block, mode, dst,
                     int(g() % 9) - 4, mode != 1 || shape[1] == 1);
          }
        }
      if (quick) break;
    }
  // 2. odd K (generic path), blocks that do not divide K, large blocks
  for (const auto fa :
       {Format::kMF4Q, Format::kMF6Q, Format::kMF8Q, Format::kMF16Q})
    for (const auto fb : {Format::kMF8Q, Format::kMF4U}) {
      run_case(fa, fb, 9, 3, 37, 0, 0, Format::kMF8Q, 0, true);
      run_case(fa, fb, 9, 3, 100, 32, 0, Format::kMF16Q, 1,
               true);  // K % block != 0
      run_case(fa, fb, 5, 2, 512, 256, 0, Format::kMF8Q, 0, true);  // block 256
      run_case(fa, fb, 4, 2, 1024, 512, 1, Format::kMF16Q, 0, true);
      run_case(fa, fb, 9, 3, 288, 96, 0, Format::kMF8Q, 0,
               true);  // 3 groups per block (not a power of two)
      run_case(fa, fb, 9, 40, 288, 96, 0, Format::kMF8Q, 0, true);
      run_case(fa, fb, 20, 40, 1024, 256, 1, Format::kMF16Q, 2,
               true);  // d_b needs int64 (WideD), tile kernel
      run_case(fa, fb, 70, 1, 1000, 64, 0, Format::kMF8Q, 0,
               true);  // K tail with blocks
      run_case(fa, fb, 70, 33, 1001, 128, 3, Format::kMF8Q, 0, true);
      run_case(fa, fb, 70, 33, 37, 0, 3, Format::kMF8Q, 0, true);
      run_case(fa, fb, 3, 2, 8192, 8192, 1, Format::kMF16Q, 0,
               true);  // one block of 8192, long
    }
  // 3. long K: int32 flush boundaries with extreme codes
  for (const size_t K : Sizes{65536, 262144, size_t(300000) / 32 * 32})
    for (const int block : {0, 32, 128}) {
      run_case(Format::kMF8Q, Format::kMF8Q, 3, 1, K, block, 1, Format::kMF16Q,
               6, true);
      run_case(Format::kMF8Q, Format::kMF8Q, 40, 2, K, block, 1, Format::kMF16Q,
               6, false);
      run_case(Format::kMF6Q, Format::kMF8U, 70, 17, K / 8, block, 1,
               Format::kMF16Q, 6, false);
      run_case(Format::kMF4Q, Format::kMF6U, 3, 70, K / 8, block, 1,
               Format::kMF16Q, 3, false);
    }
  // 3b. skinny shapes: split-K over the K axis (grid must fill the SMs), all
  // kernels
  for (const int block : {0, 32, 256}) {
    run_case(Format::kMF4Q, Format::kMF8Q, 20, 1, 65536, block, 0,
             Format::kMF16Q, 3, true);  // GEMV split-K
    run_case(Format::kMF8Q, Format::kMF8Q, 3, 1, 100000, block, 1,
             Format::kMF16Q, 6, true);  // extremes, odd K
    run_case(Format::kMF6U, Format::kMF4Q, 5, 8, 32768, block, 0,
             Format::kMF16Q, 2, true);  // NV = 8 split-K
    run_case(Format::kMF6Q, Format::kMF8U, 70, 40, 16384, block, 0,
             Format::kMF16Q, 2, false);  // tile split-K
    run_case(Format::kMF4U, Format::kMF4Q, 16, 33, 40000, block, 3,
             Format::kMF8Q, 0, false);  // tile (4,1) split-K
    run_case(Format::kMF16Q, Format::kMF8Q, 7, 3, 20000, block, 0,
             Format::kMF16Q, 0, true);  // wide split-K
    run_case(Format::kMF8Q, Format::kMF16U, 40, 36, 5000, block, 1,
             Format::kMF16Q, 8, false);  // wide tile
    run_case(Format::kMF16Q, Format::kMF16Q, 33, 37, 3000, block, 0,
             Format::kMF16Q, 8, false);
  }
  run_case(Format::kMF8Q, Format::kMF8Q, 4, 2, 0, 0, 0, Format::kMF8Q, 0,
           true);  // K = 0
  // 3b2. 9..16 vectors (unblocked GEMV kernel), tails
  for (const Format fa :
       {Format::kMF4Q, Format::kMF6U, Format::kMF6Q, Format::kMF8Q})
    for (const size_t N : Sizes{9, 12, 16})
      for (const size_t K : Sizes{32, 100, 1000, 4096})
        for (const int mode : {0, 1, 3}) {
          run_case(fa, Format::kMF8Q, 37, N, K, 0, mode, Format::kMF16Q, 3,
                   mode == 0);
          run_case(fa, Format::kMF6U, 130, N, K, 0, mode, Format::kMF8Q, 0,
                   false);
        }
  // 3c. prepared-tile kernels (N >= 64): all narrow pairs, blocked and
  // unblocked, tails, odd block sizes
  for (const Format fa : {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                          Format::kMF6U, Format::kMF8Q, Format::kMF8U})
    for (const Format fb : {Format::kMF4Q, Format::kMF6U, Format::kMF6Q,
                            Format::kMF8Q, Format::kMF8U}) {
      for (const int block : {0, 32, 64, 96, 128, 256})
        for (const int mode : {0, 1, 3}) {
          const size_t K = block == 96 ? 288 : block ? 512 : 160;
          run_case(fa, fb, 70, 70, K + (block ? 0 : 5), block, mode,
                   Format::kMF16Q, 3, mode == 0);
          run_case(fa, fb, 130, 131, K, block, mode, Format::kMF8Q, 1, false);
        }
      run_case(fa, fb, 70, 75, 3000, 0, 1, Format::kMF16Q, 6,
               false);  // split-K, extremes
      run_case(fa, fb, 70, 75, 4096, 32, 0, Format::kMF16Q, 3, false);
      run_case(fa, fb, 70, 75, 4096, 128, 3, Format::kMF16Q, 3, false);
    }
  mf_test::Run(list, 2026, ::RunCase);
  printf("sections 1-3 done: %ld cases, %ld failures\n",
         mf_test::Cases().load(), mf_test::Fails().load());
  // 4. empty operands (M = 0 or N = 0) launch nothing and raise no error
  for (const int empty : {0, 1}) {
    std::mt19937 gen(7);
    const Tensor A = Make(gen, empty ? 0 : 5, 64, Format::kMF8U, 0, 0, 0),
                 B = Make(gen, empty ? 5 : 0, 64, Format::kMF4U, 0, 0, 0);
    const DeviceTensor dA(A), dB(B);
    cuda::OutSpec o;
    o.kind = 0;
    o.dst = Format::kMF8U;
    o.ptr = nullptr;
    cuda::GemmOut(dA, dB, o);
    cuda::GemvTry(dA, dB, o);
    MF_CUDA_CHECK(cudaDeviceSynchronize());
    ++mf_test::Cases();
  }
  // 5. cancellation to exact zero and the sign of zero
  {
    Tensor A(2, 64, Format::kMF8Q), B(3, 64, Format::kMF8Q);
    for (size_t i = 0; i < 64; ++i) {
      A.Set(i, 0x30);
      A.Set(64 + i, 0x80);
    }  // +1 row, -0 row
    for (size_t i = 0; i < 64; ++i) {
      B.Set(i, i < 32 ? 0x30 : 0xB0);
      B.Set(64 + i, 0x00);
      B.Set(128 + i, 0x30);
    }
    const DeviceTensor dA(A), dB(B);
    Options o;
    o.beta = Scalar(0);
    const Tensor want = ref::Gemm(A, B, o), got = cuda::Gemm(dA, dB);
    CHECK(Same(got, want), "zero sign");
    ++mf_test::Cases();
  }
  printf("%s: %ld cases, %ld failures\n", mf_test::Fails() ? "FAILED" : "OK",
         mf_test::Cases().load(), mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
