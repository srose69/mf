// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// gemm.hpp against mf::core::ref::gemm: all Q/U pairs, blocks, scales, extreme
// codes, alpha/beta/C, float outputs. The format pairs, the long and the skinny
// cases run in parallel (support/harness.hpp).
#include <print>

#include "common.hpp"
namespace {
struct Pair {
  Format fa, fb;
  int block;
  Fill fill;
  size_t K;
};
const Format kQf[] = {Format::kMF4Q,  Format::kMF4U, Format::kMF6Q,
                      Format::kMF6U,  Format::kMF8Q, Format::kMF8U,
                      Format::kMF16Q, Format::kMF16U};
// One format pair: the exact dots of the integer path and the gemm output (one
// of four kinds of output) against the reference; every third case the float
// outputs too.
void PairCase(const Pair& c, std::mt19937& g, size_t index) {
  const Format fa = c.fa, fb = c.fb;
  const int block = c.block;
  const Fill fill = c.fill;
  const size_t K = c.K;
  const bool wide = fa == Format::kMF16Q || fa == Format::kMF16U ||
                    fb == Format::kMF16Q || fb == Format::kMF16U;
  if (wide && (K > 128 || fill == kExtreme) && g() % 3)
    return;  // the wide path is slow in the reference
  const size_t M = 1 + g() % 40, N0 = 1 + g() % 40;
  const size_t N = g() % 4 == 0 ? 1 + g() % 3 : N0;
  const int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
  const bool neg = block && g() % 3 == 0;
  const Tensor A = Make(g, M, K, fa, sa, block, fill, neg),
               B = Make(g, N, K, fb, sb, block, fill, neg);
#if defined(__AVX2__)  // without AVX2 every pair runs on the reference path
  CHECK(detail::SelectPath(A, B) != detail::Path::kReference,
        "reference selected %s x %s", Name(fa), Name(fb));
#endif
  std::vector<i128> dots;
  if (detail::FastOk(A, B)) {
    const bool ok = detail::ComputeDots(A, B, dots);
    if (ok)
      CHECK(dots == RefDots(A, B),
            "dots %s x %s block %d fill %d K=%zu M=%zu N=%zu", Name(fa),
            Name(fb), block, int(fill), K, M, N);
  }
  Options o;
  const Tensor cm = Make(g, M, N, kQf[g() % 8], int(g() % 9) - 4, 0, kRandom);
  const Tensor* cp = nullptr;
  switch (g() % 4) {
    case 0:
      o.out = kQf[g() % 8];
      o.scale = PickOutScale(A, B, o.out, int(g() % 4));
      break;
    case 1:
      o.alpha = Scalar(int(g() % 7) - 3, int(g() % 9) - 4);
      o.beta = Scalar(int(g() % 5) - 2, int(g() % 9) - 4);
      o.scale = PickOutScale(A, B, fa, 2) + 1;
      cp = &cm;
      break;
    case 2:
      o.out = Format::kMF16Q;
      o.scale = PickOutScale(A, B, Format::kMF16Q, 1);
      break;
    default:
      o.scale = PickOutScale(A, B, fa, int(g() % 3));
      break;
  }
  const Tensor y = Gemm(A, B, o, cp);
  Options ro = o;
  ro.kernel = Kernel::kReference;
  const Tensor r = ref::Gemm(A, B, ro, cp);
  CHECK(Same(y, r), "gemm %s x %s block %d fill %d K=%zu M=%zu N=%zu", Name(fa),
        Name(fb), block, int(fill), K, M, N);
  if (index % 3 == 0) {
    for (const Source s : {Source::kFP32, Source::kFP16, Source::kBF16}) {
      std::vector<uint32_t> o1(M * N), o2(M * N);
      const unsigned f1 = GemmFloat(A, B, s, o1.data()),
                     f2 = ref::GemmFloat(A, B, s, o2.data());
      CHECK(f1 == f2 && o1 == o2, "float out %s x %s block %d fill %d",
            Name(fa), Name(fb), block, int(fill));
    }
  }
  ++mf_test::Cases();
}
}  // namespace
int main() {
  std::mt19937 g(4242);
  std::vector<Pair> pairs;
  for (const Format fa : kQf)
    for (const Format fb : kQf)
      for (const int block : {0, 32, 64, 128, 256, 512})
        for (const Fill fill : {kRandom, kExtreme, kZeros, kSparse})
          for (const size_t K :
               {size_t(128), size_t(1024), size_t(1024 + 128), size_t(1),
                size_t(33), size_t(100), size_t(1000)})
            pairs.push_back({fa, fb, block, fill, K});
  mf_test::Run(pairs, 4242, [&](const Pair& c, std::mt19937& gc) {
    PairCase(c, gc, size_t(&c - pairs.data()));
  });
  size_t cases = size_t(mf_test::Cases());
  // negative block scales and K tails (K not a multiple of 32 runs unblocked)
  for (int rep = 0; rep < 60; ++rep) {
    const size_t K = 32 * (1 + g() % 8) + (rep % 2 ? 5 : 0);
    const int block = (K % 32 == 0) ? 32 : 0;
    const Tensor A = Make(g, 7, K, Format::kMF8Q, 0, block, kRandom, true),
                 B = Make(g, 9, K, Format::kMF6U, 0, block, kRandom, true);
    Options o;
    o.scale = PickOutScale(A, B, Format::kMF8Q, 1);
    CHECK(Same(Gemm(A, B, o), ref::Gemm(A, B, o)), "gemm fallback K=%zu", K);
    ++cases;
  }
  // operands the integer path does not cover run on the reference: K = 0 (the
  // result is beta * C), blocks of 8 and 16, blocks that are not multiples of
  // 32
  for (const Format fa : {Format::kMF4Q, Format::kMF8U, Format::kMF16Q})
    for (const Format fb : {Format::kMF6U, Format::kMF16U}) {
      const Tensor A0(5, 0, fa), B0(7, 0, fb);
      CHECK(!detail::FastOk(A0, B0), "K = 0 takes the integer path");
      Options o0;
      o0.out = Format::kMF8Q;
      o0.alpha = Scalar(3, 1);
      const Tensor c0 = Make(g, 5, 7, Format::kMF8Q, 0, 0, kRandom);
      CHECK(Same(Gemm(A0, B0, o0, &c0), ref::Gemm(A0, B0, o0, &c0)),
            "gemm K = 0 %s x %s", Name(fa), Name(fb));
      Options z;
      z.out = Format::kMF8Q;
      const Tensor yz = Gemm(A0, B0, z);
      bool zero = true;
      for (size_t i = 0; i < yz.Size(); ++i) zero &= yz.Get(i) == 0;
      CHECK(zero && !yz.flags, "gemm K = 0 without C is +0 (%s x %s)", Name(fa),
            Name(fb));
      std::vector<uint32_t> f1(35, 7), f2(35, 9);
      CHECK(GemmFloat(A0, B0, Source::kFP32, f1.data()) ==
                    ref::GemmFloat(A0, B0, Source::kFP32, f2.data()) &&
                f1 == f2,
            "gemm_float K = 0");
      ++cases;
      for (const int block : {8, 16, 24, 40})
        for (const size_t K : {size_t(5 * block), size_t(5 * block + 3)}) {
          const Tensor A = Make(g, 6, K, fa, 0, block, kRandom, true),
                       B = Make(g, 9, K, fb, 0, block, kRandom, true);
          CHECK(!detail::FastOk(A, B), "block %d takes the integer path",
                block);
          Options o;
          o.scale = PickOutScale(A, B, fa, 1);
          CHECK(Same(Gemm(A, B, o), ref::Gemm(A, B, o)),
                "gemm block %d %s x %s K=%zu", block, Name(fa), Name(fb), K);
          ++cases;
        }
    }
  {  // operands with different block sizes are rejected
    const Tensor A = Make(g, 4, 64, Format::kMF8Q, 0, 32, kRandom),
                 B = Make(g, 5, 64, Format::kMF8Q, 0, 64, kRandom);
    bool threw = false;
    try {
      Gemm(A, B);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, "blocks of different size accepted");
    ++cases;
  }
  {  // FP32 output into a float buffer
    const Tensor A = Make(g, 11, 96, Format::kMF6Q, 0, 32, kRandom),
                 B = Make(g, 6, 96, Format::kMF8U, 0, 32, kRandom);
    std::vector<float> f(66);
    std::vector<uint32_t> w(66);
    const unsigned got_flags = GemmF32(A, B, f.data()),
                   want_flags = ref::GemmFloat(A, B, Source::kFP32, w.data());
    CHECK(got_flags == want_flags && SameBits(f, w), "gemm_f32");
    ++cases;
  }
  // long K: sums beyond int32 (extreme codes) and the int64 bound
  struct Long {
    Format f;
    int block;
  };
  std::vector<Long> longs;
  for (const Format f : {Format::kMF8Q, Format::kMF4Q, Format::kMF6Q})
    for (const int block : {0, 32, 128}) longs.push_back({f, block});
  mf_test::Run(longs, 4243, [](const Long& c, std::mt19937&) {
    const Format f = c.f;
    const int block = c.block;
    const size_t K = 1 << 18;
    Tensor A(7, K, f, 0, block), B(19, K, f, 0, block);
    const uint32_t mx = (1u << (BitsOf(f) - 1)) - 1;
    for (size_t i = 0; i < A.Size(); ++i)
      A.Set(i, mx | (i % 5 == 3 ? mx + 1 : 0));
    for (size_t i = 0; i < B.Size(); ++i)
      B.Set(i, mx | (i % 7 == 1 ? mx + 1 : 0));
    if (block) {
      for (size_t i = 0; i < 7 * A.BlocksPerRow(); ++i)
        A.SetBscale(i / A.BlocksPerRow(), i % A.BlocksPerRow(), 0x7fff);
      for (size_t i = 0; i < 19 * B.BlocksPerRow(); ++i)
        B.SetBscale(i / B.BlocksPerRow(), i % B.BlocksPerRow(), 0x7ffe);
    }
    std::vector<i128> dots;
#if defined(__AVX2__)  // without AVX2 there is no integer path to check
    CHECK(detail::ComputeDots(A, B, dots) && dots == RefDots(A, B),
          "long K dots %s block %d", Name(f), block);
#endif
  });
  cases += longs.size();
  // skinny shapes: many cores, few tiles -> split-K slices merged exactly
  struct Skinny {
    Format fa, fb;
    int block;
  };
  std::vector<Skinny> skinny;
  for (const Format fa :
       {Format::kMF4Q, Format::kMF6U, Format::kMF8Q, Format::kMF6Q})
    for (const Format fb : {Format::kMF6U, Format::kMF8Q})
      for (const int block : {0, 32, 256}) skinny.push_back({fa, fb, block});
  mf_test::Run(skinny, 4244, [](const Skinny& c, std::mt19937& gs) {
    const Format fa = c.fa, fb = c.fb;
    const int block = c.block;
    const size_t M = 8 + gs() % 9, N = 1 + gs() % 20,
                 K = 16384 + 32 * (gs() % 7);
    const Tensor A = Make(gs, M, K, fa, 0, block, kExtreme),
                 B = Make(gs, N, K, fb, 0, block,
                          gs() % 2 ? kExtreme : kRandom);
    std::vector<i128> dots;
#if defined(__AVX2__)
    CHECK(detail::ComputeDots(A, B, dots) && dots == RefDots(A, B),
          "split-K %s x %s block %d M=%zu N=%zu K=%zu", Name(fa), Name(fb),
          block, M, N, K);
#endif
    if (N == 1) {
      std::vector<i128> d1(M);
      GemvDots(A, B, d1.data());
      CHECK(d1 == RefDots(A, B), "split-K gemv");
    }
  });
  cases += skinny.size();
  std::println("gemm: {} cases, {} ({} failures)", cases,
               mf_test::Fails() ? "FAILED" : "OK", mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
