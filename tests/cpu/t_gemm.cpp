// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The CPU kernels of the BSMF weights of width MF_TEST_W (one program per
// width, built by tests/CMakeLists.txt) against the scalar reference on random
// shapes, random data and worst-case data for the accumulators: the exact
// results acc Q (128 bit) and the MF16 codes; MF8-A and MF16-A activations (a
// scale byte per block of 32); modes: 0 random data, 1 extreme codes, 2 every
// element at the top node, 3 the same with random signs; every range q of the
// relative code; the weights in layout kDword (the Intel kernels) and the same
// codes in layout kLane (the reference): the results are equal bit for bit;
// rows whose last chunk is partial (DecodeRow); the MF16-A output with its
// scale rule at the exact boundary. Format-independent checks (the headers of
// the weights, the encoders of the activations) run in the program of width 4.
// The cases run in parallel (support/harness.hpp).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>

#include "kernels/reference/gemm.hpp"
#include "mf/encode.hpp"
#include "mf/gemm.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"
#ifndef MF_TEST_W
#error "define MF_TEST_W (4, 6 or 8)"
#endif
using namespace mf;
namespace {
// The kernel of width MF_TEST_W, block b and the activation format of X
// (mf::Gemm<W, A>: the instance of this width and no other).
template <class A>
void FastActs(const BsmfView& A_, const ActView& X, const Out& o) {
  constexpr int kW = MF_TEST_W;
  if (A_.b == 8)
    Gemm<Bsmf<kW, 8>, A>(A_, X, o);
  else if (A_.b == 16)
    Gemm<Bsmf<kW, 16>, A>(A_, X, o);
  else
    Gemm<Bsmf<kW, 32>, A>(A_, X, o);
}
void Fast(const BsmfView& A, const ActView& X, const Out& o) {
  if (X.w == 16)
    FastActs<Mf16a>(A, X, o);
  else
    FastActs<Mf8a>(A, X, o);
}
void ExactFast(const BsmfView& A, const ActView& X, i128* e) {
  Out o;
  o.exact = e;
  Fast(A, X, o);
}
void ExactRef(const BsmfView& A, const ActView& X, i128* e) {
  Out o;
  o.exact = e;
  reference::Gemm(A, X, o);
}
void Mf16Fast(const BsmfView& A, const ActView& X, int ko, uint16_t* c) {
  Out o;
  o.code = c;
  Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
  Fast(A, X, o);
}
void Mf16aFast(const BsmfView& A, const ActView& X, int ko, uint16_t* c,
               uint8_t* s, i128* e) {
  Out o;
  o.code = c;
  o.scale = s;
  o.exact = e;
  o.ystride = Mf16aYstride(A.rows);
  o.sstride = Mf16aSstride(A.rows);
  Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
  Fast(A, X, o);
}
struct Shape {
  int b;
  size_t M, N, K;
  int mode;
  int xw;
  bool q;
};  // xw: the bits of the activation codes, 8 (MF8-A) or 16 (MF16-A); q: the
    // weights are of profile Q

// Returns the table of steps of a tensor of profile Q: random ones, and for the
// modes of the worst case of the sums (the codes at extremes) the largest that
// equal steps give. Null for profile U.
std::vector<uint8_t> StepsOf(const Shape& c, std::mt19937& g) {
  if (!c.q) return {};
  return RandomSteps(g, MF_TEST_W, c.mode > 0);
}

const uint8_t* DataOf(const std::vector<uint8_t>& steps) {
  return steps.empty() ? nullptr : steps.data();
}
// The fast kernels against the reference: static MF16 and exact results, then
// MF16-A at the random output scale and at one that puts every block in the
// static range.
void RandomCase(const Shape& c, std::mt19937& g) {
  const int w = MF_TEST_W;
  const size_t M = c.M, N = c.N, K = c.K;
  const std::vector<uint8_t> steps = StepsOf(c, g);
  auto da =
      RandomTensor(g, M, K, w, c.b, c.mode > 0, Layout::kDword, DataOf(steps));
  auto dx = RandomAct(g, N, K, int(g() % 7) - 3, c.mode > 0, c.xw);
  if (c.mode >= 2) {
    Saturate(da, c.mode == 3, g);
    SaturateAct(dx, c.mode == 3, g);
  }
  const BsmfView A = ParseBsmf(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  std::vector<i128> x(M * N), y(M * N);
  std::vector<uint16_t> cx(M * N), cy(M * N);
  const int ko = int(g() % 9) - 4;
  ExactFast(A, X, x.data());
  ExactRef(A, X, y.data());
  Mf16Fast(A, X, ko, cx.data());
  {
    Out o;
    o.code = cy.data();
    Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
    reference::Gemm(A, X, o);
  }
  MF_EXPECT(x == y && cx == cy, "w=%d b=%d %zux%zux%zu mode=%d xw=%d q=%d", w,
            c.b, M, N, K, c.mode, c.xw, int(c.q));
  // the same codes in layout kLane: the entry takes the reference, the results
  // are those of the Intel kernel bit for bit
  {
    const auto dl = Relayout(da.data(), da.size(), Layout::kLane);
    const BsmfView L = ParseBsmf(dl.data(), dl.size());
    std::vector<i128> xl(M * N);
    std::vector<uint16_t> cl(M * N);
    Out o;
    o.exact = xl.data();
    o.code = cl.data();
    Mf16Scales(L.t, X.Exponent(), ko, o.mt, o.E);
    Fast(L, X, o);
    MF_EXPECT(L.layout == Layout::kLane && xl == x && cl == cx,
              "layout kLane (reference) against kDword (kernel) w=%d b=%d "
              "%zux%zux%zu mode=%d xw=%d q=%d",
              w, c.b, M, N, K, c.mode, c.xw, int(c.q));
  }
  // MF16-A output: codes (padding included), scale bytes and the exact results
  // of the fast kernels against the scalar reference; a canary fills the
  // buffers first
  const size_t ys = Mf16aYstride(M), ss = Mf16aSstride(M);
  int kos[2] = {ko, ko};
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {  // an output scale with every |N_j| 2^E below 2^14: all
                      // blocks are in the static range, all scale bytes 0
      int64_t mt0;
      int E0;
      Mf16Scales(A.t, X.Exponent(), 0, mt0, E0);
      u128 mx = 0;
      for (const i128 v : x) {
        const u128 a = v < 0 ? u128(0) - u128(v) : u128(v);
        mx = std::max(mx, a * u128(mt0 < 0 ? -mt0 : mt0));
      }
      kos[1] = E0 - (14 - BitLength(mx));
    }
    std::vector<i128> ex(M * N, 7), ey(M * N, 9);
    std::vector<uint16_t> ca(N * ys, 0xABCD), cb(N * ys, 0x1234);
    std::vector<uint8_t> sa(N * ss, 0xAB), sb(N * ss, 0x12);
    Mf16aFast(A, X, kos[pass], ca.data(), sa.data(), ex.data());
    {
      Out o;
      o.exact = ey.data();
      o.code = cb.data();
      o.scale = sb.data();
      o.ystride = ys;
      o.sstride = ss;
      Mf16Scales(A.t, X.Exponent(), kos[pass], o.mt, o.E);
      reference::Gemm(A, X, o);
    }
    bool ok = ex == ey && ca == cb && sa == sb;
    if (pass ==
        1) {  // static identity: bytes 0 and the codes of the static format
      std::vector<uint16_t> cs(M * N);
      Mf16Fast(A, X, kos[1], cs.data());
      for (size_t n = 0; n < N; ++n)
        for (size_t m = 0; m < M; ++m) ok &= ca[n * ys + m] == cs[m * N + n];
      for (size_t n = 0; n < N; ++n)
        for (size_t b = 0; b < (M + 31) / 32; ++b) ok &= sa[n * ss + b] == 0;
    }
    MF_EXPECT(ok, "MF16-A pass %d w=%d b=%d %zux%zux%zu mode=%d xw=%d q=%d",
              pass, w, c.b, M, N, K, c.mode, c.xw, int(c.q));
  }
}
// The scale rule of MF16-A at its exact boundary (MakeBoundary): the fast
// kernels against the scalar reference for a sweep of output scales.
void BoundaryCase(const Shape& c, std::mt19937& g) {
  const size_t M = c.M, N = c.N;
  std::vector<uint8_t> da, dx;
  // The element code 1 must be the lattice integer 1 (the first step is 1).
  std::vector<uint8_t> steps = StepsOf(c, g);
  if (!steps.empty()) steps[0] = 1;
  MakeBoundary(g, MF_TEST_W, c.b, M, N, 96, da, dx, c.xw, Layout::kDword,
               DataOf(steps));
  const BsmfView A = ParseBsmf(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  const size_t ys = Mf16aYstride(M), ss = Mf16aSstride(M);
  for (int ko = -9; ko <= 9; ++ko) {
    std::vector<i128> ex(M * N), ey(M * N);
    std::vector<uint16_t> ca(N * ys), cb(N * ys);
    std::vector<uint8_t> sa(N * ss), sb(N * ss);
    Mf16aFast(A, X, ko, ca.data(), sa.data(), ex.data());
    {
      Out o;
      o.exact = ey.data();
      o.code = cb.data();
      o.scale = sb.data();
      o.ystride = ys;
      o.sstride = ss;
      Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
      reference::Gemm(A, X, o);
    }
    MF_EXPECT(ex == ey && ca == cb && sa == sb,
              "boundary w=%d b=%d xw=%d q=%d %zux%zu ko=%d", MF_TEST_W, c.b,
              c.xw, int(c.q), M, N, ko);
  }
}
// Rows whose last chunk is partial (cols % 32 != 0: blocks that do not divide
// 32, a weight tensor may have them, the activations of a product may not), in
// both layouts: DecodeRow writes exactly cols values, equal to the lattice
// integers of the codes (code(r, k)); the padding of the last chunk is not part
// of the row.
void OddCase(const Shape& c, std::mt19937& g) {
  const int w = MF_TEST_W;
  const size_t cols = c.K;
  const bool extreme = c.mode != 0;
  const std::vector<uint8_t> steps = StepsOf(c, g);
  bool ok = true;
  for (const Layout layout : {Layout::kLane, Layout::kDword}) {
    auto da = RandomTensor(g, 4, cols, w, c.b, extreme, layout, DataOf(steps));
    const BsmfView A = ParseBsmf(da.data(), da.size());
    for (size_t r = 0; r < A.rows; ++r) {
      std::vector<int16_t> out(cols + 8, int16_t(0x5A5A));
      DecodeRow(A, r, out.data());
      for (size_t k = 0; k < cols; ++k) {
        ok &= out[k] == A.lattice.SignedK(A.Code(r, k));
      }
      for (size_t k = cols; k < out.size(); ++k)
        ok &= out[k] == int16_t(0x5A5A);  // nothing written past the row
    }
  }
  MF_EXPECT(ok, "odd cols w=%d cols=%zu b=%d q=%d: decode_row", w, cols, c.b,
            int(c.q));
}
// ParseBsmf and ParseAct reject non-finite scales, a range q outside the
// table, a layout, a profile or reserved bytes that are not those of the
// format, shapes that are not BSMF ones, overlong rows and truncated tensors;
// the encoder of MF8-A rejects non-finite activations and encodes zero ones as
// zero codes and scale bytes.
void HeaderChecks() {
  std::mt19937 g(5);
  auto rejects = [&](auto fn, const char* word) {
    try {
      fn();
    } catch (const std::invalid_argument& e) {
      return std::string(e.what()).find(word) != std::string::npos;
    }
    return false;
  };
  const auto valid =
      RandomTensor(g, 1, 32, 4, 32);  // a tensor of 1 x 32 values; the cases
                                      // below change bytes of its header
  auto patched = [&](size_t at, const void* bytes, size_t n) {
    auto h = valid;
    std::memcpy(h.data() + at, bytes, n);
    return h;
  };
  auto byte_at = [&](size_t at, uint8_t v) { return patched(at, &v, 1); };
  auto raw_header =
      [](uint32_t rows, uint32_t cols, int w,
         int b) {  // the 32 bytes of a header of profile U, without the regions
        std::vector<uint8_t> h(64, 0);
        std::memcpy(h.data(), "BSMF", 4);
        h[4] = uint8_t(w);
        h[5] = uint8_t(b);
        h[6] = 9;
        std::memcpy(h.data() + 8, &rows, 4);
        std::memcpy(h.data() + 12, &cols, 4);
        const float t = 1.0f;
        std::memcpy(h.data() + 16, &t, 4);
        return h;
      };
  auto act_header = [](uint32_t rows, uint32_t cols, int layout, int w = 8) {
    std::vector<uint8_t> h(64, 0);
    std::memcpy(h.data(), "MFAC", 4);
    h[4] = uint8_t(w);
    h[5] = uint8_t(layout);
    std::memcpy(h.data() + 8, &rows, 4);
    std::memcpy(h.data() + 12, &cols, 4);
    return h;
  };
  bool ok = true;
  for (const float t : {NAN, INFINITY}) {
    const auto h = patched(16, &t, 4);
    ok &= rejects([&] { ParseBsmf(h.data(), h.size()); }, "header");
  }
  MF_EXPECT(ok, "ParseBsmf accepts a non-finite scale");
  const auto hq0 = byte_at(6, uint8_t(kQMin - 1)),
             hq1 = byte_at(6, uint8_t(kQMax + 1));
  MF_EXPECT(rejects([&] { ParseBsmf(hq0.data(), hq0.size()); }, "header") &&
                rejects([&] { ParseBsmf(hq1.data(), hq1.size()); }, "header"),
            "ParseBsmf accepts a range q outside %d..%d", kQMin, kQMax);
  ok = true;  // the layout and the profile are 0 or 1, the reserved bytes 0
  for (const size_t at :
       {size_t(7), size_t(20), size_t(21), size_t(22), size_t(23)}) {
    const auto h = byte_at(at, 2);
    ok &= rejects([&] { ParseBsmf(h.data(), h.size()); }, "header");
  }
  MF_EXPECT(ok,
            "ParseBsmf accepts a layout, a profile or reserved bytes that are "
            "not those of the format");
  const auto s1 = raw_header(1, 32, 5, 32), s2 = raw_header(1, 32, 4, 24),
             s3 = raw_header(0, 32, 4, 32), s4 = raw_header(1, 0, 4, 32),
             s5 = raw_header(1, 40, 4, 32),
             s6 = raw_header(1, uint32_t(kMaxCols + 32), 4, 32);
  MF_EXPECT(rejects([&] { ParseBsmf(s1.data(), s1.size()); }, "shape") &&
                rejects([&] { ParseBsmf(s2.data(), s2.size()); }, "shape") &&
                rejects([&] { ParseBsmf(s3.data(), s3.size()); }, "shape") &&
                rejects([&] { ParseBsmf(s4.data(), s4.size()); }, "shape") &&
                rejects([&] { ParseBsmf(s5.data(), s5.size()); }, "shape") &&
                rejects([&] { ParseBsmf(s6.data(), s6.size()); }, "shape"),
            "ParseBsmf accepts a width, a block, a number of rows or columns "
            "that is not a BSMF one");
  const uint32_t rows = 1000000;
  const auto s7 = patched(
      8, &rows, 4);  // the regions of 10^6 rows do not fit the bytes of one row
  MF_EXPECT(rejects([&] { ParseBsmf(s7.data(), s7.size()); }, "truncated"),
            "ParseBsmf accepts a tensor shorter than its header");
  // the activations: a header whose sizes wrap (16 + (align16(cols) +
  // align16(cols / 32)) rows = 2^64) and overlong rows
  const auto h2 = act_header(4253133195u, 4205782176u, 1);
  MF_EXPECT(rejects([&] { ParseAct(h2.data(), h2.size()); }, "truncated"),
            "parse_act accepts a wrapping header");
  const auto h6 = act_header(0, uint32_t(kMaxCols + 32), 1),
             h6w = act_header(0, uint32_t(kMaxCols + 32), 1, 16);
  MF_EXPECT(rejects([&] { ParseAct(h6.data(), h6.size()); }, "longer") &&
                rejects([&] { ParseAct(h6w.data(), h6w.size()); }, "longer"),
            "overlong rows accepted");
  // there are no static activations, and only the widths 8 and 16
  const auto h7 = act_header(1, 32, 0), h7w = act_header(1, 32, 0, 16),
             h8 = act_header(1, 32, 1, 12), h9 = act_header(1, 48, 1, 16);
  MF_EXPECT(rejects([&] { ParseAct(h7.data(), h7.size()); }, "static") &&
                rejects([&] { ParseAct(h7w.data(), h7w.size()); }, "static") &&
                rejects([&] { ParseAct(h8.data(), h8.size()); }, "MF16-A") &&
                rejects([&] { ParseAct(h9.data(), h9.size()); }, "% 32"),
            "static, 12-bit or ragged activations accepted");
  {
    const BsmfGeometry longest(4, 32, 1, kMaxCols, Profile::kU, Layout::kDword);
    const auto ok1 = BlankBsmf(longest, 9, 1.0f, nullptr);
    bool parses = true;
    try {
      ParseBsmf(ok1.data(), ok1.size());
    } catch (...) {
      parses = false;
    }
    MF_EXPECT(parses, "ParseBsmf rejects the longest row");
  }
  auto da = RandomTensor(g, 5, 96, 6, 16),
       dx = RandomAct(g, 3, 96, 0, false, 8),
       dy = RandomAct(g, 3, 96, 0, false, 16);
  MF_EXPECT(
      rejects([&] { ParseBsmf(da.data(), da.size() - 1); }, "truncated") &&
          rejects([&] { ParseAct(dx.data(), dx.size() - 1); }, "truncated") &&
          rejects([&] { ParseAct(dy.data(), dy.size() - 1); }, "truncated"),
      "truncated tensors accepted");
  for (const double bad : {double(NAN), double(INFINITY), -double(INFINITY)}) {
    std::vector<double> x(64, 0.5);
    x[37] = bad;
    MF_EXPECT(rejects([&] { EncodeMf8a(x.data(), 2, 32); }, "non-finite"),
              "the MF8-A encoder accepts %g", bad);
    MF_EXPECT(rejects([&] { EncodeMf16a(x.data(), 2, 32); }, "non-finite"),
              "the MF16-A encoder accepts %g", bad);
  }
  for (const int w : {8, 16}) {
    const std::vector<double> z(64, 0.0);
    const auto d =
        w == 8 ? EncodeMf8a(z.data(), 2, 32) : EncodeMf16a(z.data(), 2, 32);
    const ActView X = ParseAct(d.data(), d.size());
    bool zeros = X.kx == 0 && X.w == w;
    for (size_t i = 0; i < 2; ++i) {
      for (size_t k = 0; k < 32; ++k) zeros &= X.Code(i, k) == 0;
      zeros &= X.scale[i * X.sstride] == 0;
    }
    MF_EXPECT(zeros, "the MF%d-A encoder on zero activations", w);
  }
}
}  // namespace
using Sizes = std::initializer_list<size_t>;
int main() {
  std::vector<Shape> random, bound,
      odd;  // the long rows first: the parallel loop takes the cases in order
  // Every case runs for the weights of profile U and of profile Q.
  for (const int b : {8, 16, 32})
    for (const int xw : {8, 16})
      for (int mode = 0; mode < 4; ++mode)
        for (const bool q : {false, true}) {
          for (const size_t K : Sizes{65536, 32768, 16384, 12288})
            random.push_back({b,
                              K == 65536   ? 5u
                              : K == 12288 ? 13u
                                           : 3u,
                              K == 65536   ? 3u
                              : K == 16384 ? 1u
                                           : 2u,
                              K, mode, xw, q});
          for (const size_t K : Sizes{1024, 1056, 2080, 4096, 8192}) {
            random.push_back({b, 9, 5, K, mode, xw, q});
            random.push_back({b, 24, 200, K, mode, xw, q});
            random.push_back({b, 4, 420, K, mode, xw, q});
          }
        }
  // The longest rows with the largest lattice at the top node: the sums of a
  // work item against MF8-A pass 2^63 (the kernels of profile Q keep them in
  // 128 bits).
  for (const int b : {16, 32})
    for (const int mode : {2, 3})
      random.insert(random.begin(), {b, 2, 1, size_t{1} << 19, mode, 8, true});
  for (const int b : {8, 16, 32})
    for (const int xw : {8, 16})
      for (int mode = 0; mode < 4; ++mode)
        for (const bool q : {false, true})
          for (const size_t M :
               Sizes{1, 2, 3, 5, 7, 12, 13, 31, 32, 33, 70, 97})
            for (const size_t N : Sizes{1, 2, 3, 4, 5, 6, 7, 11, 17, 40})
              for (const size_t K : Sizes{32, 96, 160, 544})
                random.push_back({b, M, N, K, mode, xw, q});
  for (const int b : {8, 16, 32})
    for (const int xw : {8, 16})
      for (const bool q : {false, true})
        for (const size_t M : Sizes{1, 5, 32, 33, 70, 130})
          for (const size_t N : Sizes{1, 2, 3, 9, 70})
            bound.push_back({b, M, N, 96, 0, xw, q});
  for (auto cb : {std::pair<size_t, int>{8, 8},
                  {24, 8},
                  {40, 8},
                  {72, 8},
                  {16, 16},
                  {48, 16},
                  {80, 16},
                  {144, 16},
                  {32, 32},
                  {96, 32}})
    for (int rep = 0; rep < 8; ++rep)
      odd.push_back({cb.second, 4, 3, cb.first, rep & 1, 8, (rep & 2) != 0});
  mf_test::Run(random, 100 + MF_TEST_W, RandomCase);
  mf_test::Run(bound, 200 + MF_TEST_W, BoundaryCase);
  mf_test::Run(odd, 300 + MF_TEST_W, OddCase);
  if (MF_TEST_W == 4) HeaderChecks();
  return mf_test::Report(
      ("cpu kernels, BSMF" + std::to_string(MF_TEST_W)).c_str());
}
