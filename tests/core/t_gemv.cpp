// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// gemv.hpp against mf::core::ref::gemm: all Q/U pairs, blocks, scales, extreme
// codes, alpha/beta/C. The format pairs and the long cases run in parallel
// (support/harness.hpp).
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
// One format pair: the exact sums and the gemv output (one of four kinds of
// output) against the reference.
void PairCase(const Pair& c, std::mt19937& g) {
  const Format fa = c.fa, fb = c.fb;
  const int block = c.block;
  const Fill fill = c.fill;
  const size_t K = c.K;
  if ((fa == Format::kMF16Q || fa == Format::kMF16U) && K > 1024 &&
      fill != kRandom)
    return;  // faster
  const size_t M = (g() % 3 == 0) ? 1 + g() % 3 : 4 + g() % 14;
  const int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
  const bool neg = block && g() % 3 == 0;
  const Tensor A = Make(g, M, K, fa, sa, block, fill, neg),
               x = Make(g, 1, K, fb, sb, block, fill, neg);
  Options o;
  o.kernel = Kernel::kAuto;
  {  // exact sums
    std::vector<i128> got(M);
    if (detail::FastOk(A, x)) {
      GemvDots(A, x, got.data());
      auto want = RefDots(A, x);
      CHECK(got == want, "dots %s x %s block %d fill %d K=%zu", Name(fa),
            Name(fb), block, int(fill), K);
    }
  }
  const Tensor cv = Make(g, M, 1, kQf[g() % 8], int(g() % 9) - 4, 0, kRandom);
  const Tensor* cp = nullptr;
  switch (g() % 4) {
    case 0:
      o.out = kQf[g() % 8];
      o.scale = PickOutScale(A, x, o.out, int(g() % 4));
      break;
    case 1:
      o.alpha = Scalar(int(g() % 7) - 3, int(g() % 9) - 4);
      o.beta = Scalar(int(g() % 5) - 2, int(g() % 9) - 4);
      o.scale = PickOutScale(A, x, fa, 2) + 1;
      cp = &cv;
      break;
    case 2:
      o.out = Format::kMF16Q;
      o.scale = PickOutScale(A, x, Format::kMF16Q, 1);
      break;
    default:
      o.scale = PickOutScale(A, x, fa, int(g() % 3));
      break;
  }
  const Tensor y = Gemv(A, x, o, cp);
  Options ro = o;
  ro.kernel = Kernel::kReference;
  const Tensor r = ref::Gemm(A, x, ro, cp);
  CHECK(Same(y, r), "gemv %s x %s block %d fill %d K=%zu M=%zu", Name(fa),
        Name(fb), block, int(fill), K, M);
  ++mf_test::Cases();
}
}  // namespace
int main() {
  std::mt19937 g(2026);
  std::vector<Pair> pairs;
  for (const Format fa : kQf)
    for (const Format fb : kQf)
      for (const int block : {0, 32, 64, 128, 256, 512})
        for (const Fill fill : {kRandom, kExtreme, kZeros, kSparse})
          for (const size_t K :
               {size_t(128), size_t(1024), size_t(2048 + 128), size_t(1),
                size_t(33), size_t(100), size_t(1000)})
            pairs.push_back({fa, fb, block, fill, K});
  mf_test::Run(pairs, 2026, PairCase);
  size_t cases = size_t(mf_test::Cases());
  // negative block scales and K tails (K not a multiple of 32 runs unblocked)
  for (int rep = 0; rep < 50; ++rep) {
    const size_t K = 32 * (1 + g() % 8) + (rep % 2 ? 3 : 0);
    const int block = (K % 32 == 0) ? 32 : 0;
    const Format fa = Format::kMF8Q, fb = Format::kMF4U;
    const Tensor A = Make(g, 5, K, fa, 0, block, kRandom, true),
                 x = Make(g, 1, K, fb, 0, block, kRandom, true);
    Options fo;
    fo.scale = PickOutScale(A, x, fa, 1);
    const Tensor y = Gemv(A, x, fo), r = ref::Gemm(A, x, fo);
    CHECK(Same(y, r), "gemv fallback K=%zu", K);
    ++cases;
  }
  // operands the integer path does not cover run on the reference: K = 0 (the
  // result is beta * c), blocks of 8 and 16, blocks that are not multiples of
  // 32
  for (const Format fa : {Format::kMF4Q, Format::kMF8U, Format::kMF16Q})
    for (const Format fb : {Format::kMF6U, Format::kMF16U}) {
      const Tensor A0(5, 0, fa), x0(1, 0, fb);
      CHECK(!detail::FastOk(A0, x0), "K = 0 takes the integer path");
      Options o0;
      o0.out = Format::kMF8Q;
      o0.alpha = Scalar(3, 1);
      const Tensor c0 = Make(g, 5, 1, Format::kMF8Q, 0, 0, kRandom);
      const Tensor y0 = Gemv(A0, x0, o0, &c0);
      CHECK(Same(y0, ref::Gemm(A0, x0, o0, &c0)), "gemv K = 0 %s x %s",
            Name(fa), Name(fb));
      Options z;
      z.out = Format::kMF8Q;
      const Tensor yz = Gemv(A0, x0, z);
      bool zero = true;
      for (size_t i = 0; i < yz.Size(); ++i) zero &= yz.Get(i) == 0;
      CHECK(zero && !yz.flags, "gemv K = 0 without c is +0 (%s x %s)", Name(fa),
            Name(fb));
      ++cases;
      for (const int block : {8, 16, 24, 40})
        for (const size_t K : {size_t(5 * block), size_t(5 * block + 3)}) {
          const Tensor A = Make(g, 6, K, fa, 0, block, kRandom, true),
                       x = Make(g, 1, K, fb, 0, block, kRandom, true);
          CHECK(!detail::FastOk(A, x), "block %d takes the integer path",
                block);
          Options o;
          o.scale = PickOutScale(A, x, fa, 1);
          CHECK(Same(Gemv(A, x, o), ref::Gemm(A, x, o)),
                "gemv block %d %s x %s K=%zu", block, Name(fa), Name(fb), K);
          ++cases;
        }
    }
  {  // operands with different block sizes are rejected
    const Tensor A = Make(g, 4, 64, Format::kMF8Q, 0, 32, kRandom),
                 x = Make(g, 1, 64, Format::kMF8Q, 0, 64, kRandom);
    bool threw = false;
    try {
      Gemv(A, x);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, "blocks of different size accepted");
    ++cases;
  }
  // long K: sums beyond int32 (MF8-Q, extreme codes) and int64 (MF16-Q)
  struct Long {
    Format f;
    int block;
  };
  std::vector<Long> longs;
  for (const Format f : {Format::kMF8Q, Format::kMF4Q, Format::kMF16Q})
    for (const int block : {0, 32}) longs.push_back({f, block});
  mf_test::Run(longs, 2027, [](const Long& c, std::mt19937&) {
    const Format f = c.f;
    const int block = c.block;
    const size_t K = f == Format::kMF16Q ? 65536 * 2 : 1 << 20;
    Tensor A(3, K, f, 0, block), x(1, K, f, 0, block);
    const uint32_t mx = (1u << (BitsOf(f) - 1)) - 1;
    for (size_t i = 0; i < A.Size(); ++i)
      A.Set(i, mx | (i % 3 == 2 ? mx + 1 : 0));
    for (size_t i = 0; i < x.Size(); ++i) x.Set(i, mx);
    if (block) {
      for (size_t i = 0; i < 3 * A.BlocksPerRow(); ++i)
        A.SetBscale(i / A.BlocksPerRow(), i % A.BlocksPerRow(), 0x7fff);
      for (size_t i = 0; i < x.BlocksPerRow(); ++i) x.BlockScales()[i] = 0x7fff;
    }
    Options o;
    o.out = Format::kMF16Q;
    o.scale = PickOutScale(A, x, Format::kMF16Q, 1);
    const Tensor y = Gemv(A, x, o), r = ref::Gemm(A, x, o);
    CHECK(Same(y, r), "gemv long K %s block %d", Name(f), block);
  });
  cases += longs.size();
  std::println("gemv: {} cases, {} ({} failures)", cases,
               mf_test::Fails() ? "FAILED" : "OK", mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
