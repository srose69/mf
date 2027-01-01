// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The CUDA kernels of the BSMF weights of width MF_TEST_W (one program per
// width, built by tests/CMakeLists.txt) against the scalar CPU reference:
// bit-identical exact results (128 bit) and MF16 codes, for MF8-A activations,
// and the MF16-A output (codes and scale bytes of the blocks of 32 outputs,
// padding included); the GEMV kernels with every number of rows per warp, the
// GEMM tile at every N, the groups of GEMV rows, the MF16-A GEMV kernel with
// one and two CTAs, the scale rule at its boundary, long and saturated rows.
// The cases run in parallel host threads (support/harness.hpp), each with its
// own stream. Run on one device: CUDA_VISIBLE_DEVICES=<id>. Mutation runs (each
// must fail): tests/README.md.
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>

#include "kernels/reference/gemm.hpp"
#include "mf/cuda.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"
#ifndef MF_TEST_W
#error "define MF_TEST_W (4, 6 or 8)"
#endif
using namespace mf;
static_assert(!std::is_copy_constructible_v<cuda::DeviceWeights> &&
                  !std::is_copy_assignable_v<cuda::DeviceWeights> &&
                  !std::is_copy_constructible_v<cuda::DeviceResult> &&
                  !std::is_copy_assignable_v<cuda::DeviceResult>,
              "the device tensors own their buffers");
namespace {
using Sizes = std::initializer_list<size_t>;
// The kinds of failure and their numbers, for the summary at the end.
struct Failures {
  std::mutex m;
  std::map<std::string, size_t> by;
};
Failures& FailureCounts() {
  static Failures f;
  return f;
}
void Failed(const std::string& what) {
  Failures& f = FailureCounts();
  const std::lock_guard<std::mutex> lock(f.m);
  ++f.by[what];
}
// The stream of the calling host thread (non-blocking: the copies of the other
// threads do not wait for it).
cudaStream_t Stream() {
  thread_local cudaStream_t s = [] {
    cudaStream_t t = nullptr;
    MF_CUDA_CHECK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
    return t;
  }();
  return s;
}
// The product on the instances of this width (mf::cuda::Gemm<W, A>) on the
// stream of the thread, synchronized.
template <int kB>
void RunB(const cuda::DeviceWeights& w, const cuda::DeviceActs& x, int ko,
          cuda::DeviceResult& y, const cuda::Options& o) {
  if (x.Width() == 16)
    cuda::Gemm<Bsmf<MF_TEST_W, kB>, Mf16a>(w, x, ko, y, o);
  else
    cuda::Gemm<Bsmf<MF_TEST_W, kB>, Mf8a>(w, x, ko, y, o);
}
void Run(const cuda::DeviceWeights& w, const cuda::DeviceActs& x, int ko,
         cuda::DeviceResult& y, cuda::Options o = {}) {
  o.stream = Stream();
  if (w.Block() == 8)
    RunB<8>(w, x, ko, y, o);
  else if (w.Block() == 16)
    RunB<16>(w, x, ko, y, o);
  else
    RunB<32>(w, x, ko, y, o);
  MF_CUDA_CHECK(cudaStreamSynchronize(o.stream));
}
// An index limit that cuts a product into pieces of 64 weight rows and 64
// activation rows (the smallest the library takes): 64 of the longest row, and
// the rows after the last one that the kernels read (the padding of the last
// group of 32 rows).
uint64_t SmallLimit(const cuda::DeviceWeights& dw, const cuda::DeviceActs& dx,
                    const cuda::DeviceResult& dy) {
  const uint64_t longest =
      std::max<uint64_t>({dw.ElementStride(), dx.Cols(), dx.ScaleStride(),
                          dy.Ystride(), dy.Sstride(), dx.Rows()});
  return 64 * longest + 31 * dw.ElementStride();
}
// Canaries in every output buffer of a result.
void Fill(const cuda::DeviceResult& y) {
  MF_CUDA_CHECK(cudaMemsetAsync(y.Codes(), 0xAB, y.CodeCount() * 2, Stream()));
  if (y.Scales())
    MF_CUDA_CHECK(
        cudaMemsetAsync(y.Scales(), 0xAB, y.Cols() * y.Sstride(), Stream()));
  if (y.ExactHi()) {
    MF_CUDA_CHECK(
        cudaMemsetAsync(y.ExactHi(), 0xAB, y.Rows() * y.Cols() * 8, Stream()));
    MF_CUDA_CHECK(
        cudaMemsetAsync(y.ExactLo(), 0xAB, y.Rows() * y.Cols() * 8, Stream()));
  }
}
// The exact results and the MF16-A codes and scale bytes of a result; false (a
// failure) if a download throws.
bool GetA(const cuda::DeviceResult& y, std::vector<i128>& e,
          std::vector<uint16_t>& c, std::vector<uint8_t>& s) {
  try {
    e = cuda::DownloadExact(y);
    Mf16aResult r = cuda::DownloadMf16a(y);
    c = std::move(r.codes);
    s = std::move(r.scales);
    return true;
  } catch (const std::runtime_error& ex) {
    mf_test::Fail("%s", ex.what());
    return false;
  }
}
bool Get(const cuda::DeviceResult& y, std::vector<i128>& e,
         std::vector<uint16_t>& c) {
  try {
    e = cuda::DownloadExact(y);
    c = cuda::DownloadMf16(y).codes;
    return true;
  } catch (const std::runtime_error& ex) {
    mf_test::Fail("%s", ex.what());
    return false;
  }
}
void CheckAOut(const char* tag, int w, int b, size_t M, size_t N, size_t K,
               int mode, const BsmfView& A, const ActView& X, int ko,
               const std::vector<i128>& want) {
  // MF16-A output: the scalar reference with the scale bytes; the CUDA codes
  // and bytes must be equal in every position (padding included), the canary
  // fills the buffers first
  const size_t ys = Mf16aYstride(M), ss = Mf16aSstride(M);
  std::vector<i128> wa(M * N, 5);
  std::vector<uint16_t> wca(N * ys, 0xABCD);
  std::vector<uint8_t> wsa(N * ss, 0xAB);
  {
    Out o;
    o.exact = wa.data();
    o.code = wca.data();
    o.scale = wsa.data();
    o.ystride = ys;
    o.sstride = ss;
    Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
    reference::Gemm(A, X, o);
  }
  const cuda::DeviceWeights dw(A);
  const cuda::DeviceActs dx(X);
  cuda::DeviceResult dy(dw, dx, Output::kMf16a, true);
  // rows per warp R (0: the tuned value) of the GEMV kernels for N <= 8, and
  // the GEMM tile at every N
  for (int rf = 0; rf < 7; ++rf) {
    const int R = rf >= 1 && rf <= 3 ? 1 << (rf - 1) : 0;
    const bool tile = rf == 4 || rf == 6;
    if (rf >= 1 && rf <= 3 && (N > 8 || (rf == 3 && N > 4))) continue;
    Fill(dy);
    cuda::Options o;
    o.rows_per_warp = R;
    o.tile_only = tile;
    if (rf == 5)
      o.index_limit = SmallLimit(dw, dx, dy);  // rf 5: cut into pieces
    // The kernel arguments are not const.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
    if (rf == 6) {
      // Borrowed codes: no planes, so the tile takes every token.
      const cuda::DeviceActs borrowed = cuda::DeviceActs::BorrowCodes(
          dx.Codes(), const_cast<uint8_t*>(dx.Scales()), dx.Rows(), dx.Cols(),
          dx.CodeStride(), dx.ScaleStride(), dx.Kx(), dx.Width());
      // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
      Run(dw, borrowed, ko, dy, o);
    } else {
      Run(dw, dx, ko, dy, o);
    }
    std::vector<i128> ga;
    std::vector<uint16_t> gca;
    std::vector<uint8_t> gsa;
    const bool got = GetA(dy, ga, gca, gsa);
    const bool ok = got && ga == wa && gca == wca && gsa == wsa;
    MF_EXPECT(ok,
              "MF16-A out, MF%d-A in: %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d "
              "R=%d tile=%d (exact %s, codes %s, scales %s)",
              X.w, tag, w, b, M, N, K, mode, R, tile,
              ga == wa ? "ok" : "differ", gca == wca ? "ok" : "differ",
              gsa == wsa ? "ok" : "differ");
    if (!ok) Failed(std::string(tag) + " MF16-A");
  }
  // one and two CTAs of the MF16-A GEMV kernel: a CTA rounds many blocks in a
  // row and reuses its buffers of sums (on any number of SMs)
  if (M > 64)
    for (unsigned ctas = 1; ctas <= 2; ++ctas) {
      Fill(dy);
      cuda::Options o;
      o.ctas = ctas;
      Run(dw, dx, ko, dy, o);
      std::vector<i128> ga;
      std::vector<uint16_t> gca;
      std::vector<uint8_t> gsa;
      const bool got = GetA(dy, ga, gca, gsa);
      const bool ok = got && ga == wa && gca == wca && gsa == wsa;
      MF_EXPECT(ok,
                "MF16-A %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d with %u CTAs",
                tag, w, b, M, N, K, mode, ctas);
      if (!ok)
        Failed(std::string(tag) + " MF16-A " + std::to_string(ctas) + " CTA");
    }
  // static identity: an output scale with every |N_j| 2^E below 2^14 puts all
  // blocks in the static range: scale bytes 0 and the codes of the static
  // kernel
  u128 mx = 0;
  for (const auto v : want) {
    const u128 m = v < 0 ? u128(0) - u128(v) : u128(v);
    mx = std::max(mx, m);
  }
  int64_t mt0;
  int E0;
  Mf16Scales(A.t, X.Exponent(), 0, mt0, E0);
  const u128 mxm = mx * u128(mt0 < 0 ? -mt0 : mt0);
  const int ko2 = E0 - (14 - BitLength(mxm));
  cuda::DeviceResult d1(dw, dx, Output::kMf16), d2(dw, dx, Output::kMf16a);
  Run(dw, dx, ko2, d1);
  Run(dw, dx, ko2, d2);
  const std::vector<uint16_t> c1 = cuda::DownloadMf16(d1).codes;
  const Mf16aResult r2 = cuda::DownloadMf16a(d2);
  bool ok = true;
  for (size_t n = 0; n < N; ++n) {
    for (size_t m = 0; m < M; ++m) ok &= r2.codes[n * ys + m] == c1[m * N + n];
    for (size_t k = 0; k < (M + 31) / 32; ++k) ok &= r2.scales[n * ss + k] == 0;
  }
  MF_EXPECT(ok, "MF16-A static identity %s w=%d b=%d M=%zu N=%zu K=%zu", tag, w,
            b, M, N, K);
  if (!ok) Failed(std::string(tag) + " MF16-A identity");
}
void RunOne(std::mt19937& g, const char* tag, int w, int b, size_t M, size_t N,
            size_t K, int mode, int xw, bool q) {
  const std::vector<uint8_t> steps =
      q ? RandomSteps(g, w, mode >= 2)
        : std::vector<uint8_t>{};  // profile Q: random steps, the largest ones
                                   // where every element is at the top node
  auto da = RandomTensor(g, M, K, w, b, mode > 0, Layout::kLane,
                         q ? steps.data() : nullptr),
       dx = RandomAct(g, N, K, int(g() % 5) - 2, mode > 0, xw);
  if (mode >= 2) {
    Saturate(da, mode == 3, g);
    SaturateAct(dx, mode == 3, g);
  }  // every element at the top node (mode 3: random signs), largest scale byte
  const BsmfView A = ParseBsmf(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  const int ko = int(g() % 7) - 3;
  std::vector<i128> want(M * N), got;
  std::vector<uint16_t> wc(M * N), gc;
  {
    Out o;
    o.exact = want.data();
    o.code = wc.data();
    Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
    reference::Gemm(A, X, o);
  }
  const cuda::DeviceWeights dw(A);
  const cuda::DeviceActs dxa(X);
  cuda::DeviceResult dy(dw, dxa, Output::kMf16, true);
  Run(dw, dxa, ko, dy);
  bool ok = Get(dy, got, gc) && got == want && gc == wc;
  CheckAOut(tag, w, b, M, N, K, mode, A, X, ko, want);
  MF_EXPECT(
      ok,
      "MF%d-A in: %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d (exact %s, codes %s)",
      xw, tag, w, b, M, N, K, mode, got == want ? "ok" : "differ",
      gc == wc ? "ok" : "differ");
  if (!ok) Failed(tag);
  // the GEMM tile at every N, static output; the canary fills the buffers first
  Fill(dy);
  cuda::Options o;
  o.tile_only = true;
  Run(dw, dxa, ko, dy, o);
  ok = Get(dy, got, gc) && got == want && gc == wc;
  MF_EXPECT(ok,
            "tile, MF%d-A in: %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d (exact "
            "%s, codes %s)",
            xw, tag, w, b, M, N, K, mode, got == want ? "ok" : "differ",
            gc == wc ? "ok" : "differ");
  if (!ok) Failed(std::string(tag) + " tile");
  // pieces of 64 weight rows and 64 activation rows, each a product of its own
  // at a 64-bit pointer
  Fill(dy);
  cuda::Options op;
  op.index_limit = SmallLimit(dw, dxa, dy);
  Run(dw, dxa, ko, dy, op);
  ok = Get(dy, got, gc) && got == want && gc == wc;
  MF_EXPECT(ok,
            "pieces, MF%d-A in: %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d (exact "
            "%s, codes %s)",
            xw, tag, w, b, M, N, K, mode, got == want ? "ok" : "differ",
            gc == wc ? "ok" : "differ");
  if (!ok) Failed(std::string(tag) + " pieces");
}
struct Shape {
  const char* tag;
  int b;
  size_t M, N, K;
  int mode;
};
// The cases to run (command line: shape=<tag> block=<b> profile=<u|q>): a case
// that is not wanted is skipped before it draws its data, so the others see the
// same data as in a full run.
struct Selection {
  std::string shape;
  int block = 0;
  int profile = -1;
};
// The command line, read once.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
Selection selection;
bool Selected(const Shape& c) {
  return (selection.shape.empty() || selection.shape == c.tag) &&
         (selection.block == 0 || selection.block == c.b);
}
// MF8-A activations for one shape (RunOne), or the scale rule at its boundary
// inside the kernels (MakeBoundary in support/random.hpp), one output scale ko
// after the other.
void ShapeCase(const Shape& c, std::mt19937& g) {
  if (!Selected(c)) return;
  if (c.mode < 0) {
    for (const int xw : {8, 16}) {
      std::vector<uint8_t> da, dx;
      MakeBoundary(g, MF_TEST_W, c.b, c.M, c.N, c.K, da, dx, xw);
      const BsmfView A = ParseBsmf(da.data(), da.size());
      const ActView X = ParseAct(dx.data(), dx.size());
      for (int ko = -9; ko <= 9; ++ko) {
        std::vector<i128> want(c.M * c.N);
        {
          Out o;
          o.exact = want.data();
          reference::Gemm(A, X, o);
        }
        CheckAOut("boundary", MF_TEST_W, c.b, c.M, c.N, c.K, 0, A, X, ko, want);
      }
    }
    return;
  }
  for (const int xw : {8, 16})
    for (const bool q : {false, true}) {
      if (selection.profile >= 0 && selection.profile != int(q)) continue;
      RunOne(g, c.tag, MF_TEST_W, c.b, c.M, c.N, c.K, c.mode, xw, q);
    }
}
}  // namespace
int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.starts_with("shape="))
      selection.shape = a.substr(6);
    else if (a.starts_with("block="))
      selection.block =
          static_cast<int>(std::strtol(a.c_str() + 6, nullptr, 10));
    else if (a == "profile=u" || a == "profile=q")
      selection.profile = a == "profile=q";
    else {
      (void)fprintf(stderr,
                    "usage: cuda_t_gemm_bsmf<W> [shape=<tag>] [block=<b>] "
                    "[profile=<u|q>]\n");
      return 2;
    }
  }
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  printf("device: %s\n", p.name);
  std::vector<Shape>
      list;  // the long rows first: the parallel loop takes the cases in order
  // The MF4-U x MF16-A packed sum switches accumulator width at K=190387.
  for (const size_t K : Sizes{190368, 190400})
    for (int mode = 2; mode < 4; ++mode)
      list.push_back({"acc64-bound", 32, 1, 1, K, mode});
  // very long rows, saturated: the int64 sums (there is no widening interval;
  // the int32 sums stay inside one block of 32)
  for (const int b : {8, 32})
    for (const size_t N : Sizes{1, 3, 8, 40})
      for (int mode = 2; mode < 4; ++mode)
        list.push_back({"xlong", b, 3, N, 196608, mode});
  // the largest rows of every kernel, saturated
  for (const int b : {16, 32})
    for (const size_t N : Sizes{1, 8, 130})
      for (int mode = 2; mode < 4; ++mode)
        list.push_back({"max", b, 6, N, 65536, mode});
  // long rows (K up to 32768), saturated operands included
  for (const int b : {8, 16, 32})
    for (const size_t M : Sizes{5, 64})
      for (const size_t K : Sizes{16384, 32768})
        for (const size_t N : Sizes{1, 3, 8, 40})
          for (int mode = 0; mode < 4; ++mode)
            list.push_back({"long", b, M, N, K, mode});
  // N of at least 64 (the GEMM tile only), random, extreme and saturated
  // operands: every element at the top node, every relative code 0, top row
  // scales
  for (const int b : {8, 16, 32})
    for (const size_t M : Sizes{5, 33, 130, 257})
      for (const size_t K : Sizes{32, 96, 544, 4096, 8192})
        for (const size_t N : Sizes{64, 65, 128, 131, 300})
          for (int mode = 0; mode < 4; ++mode)
            if (K % size_t(b) == 0 && (K <= 4096 || M <= 5))
              list.push_back({"wide", b, M, N, K, mode});
  for (const int b : {8, 16, 32})
    for (const size_t M : Sizes{1, 7, 31, 32, 33, 64, 97, 1000})
      for (const size_t K : Sizes{32, 96, 256, 1024, 4096})
        for (const size_t N : Sizes{1, 2, 3, 5, 8, 9, 33, 70})
          for (int mode = 0; mode < 2; ++mode)
            if (K % size_t(b) == 0)
              list.push_back({"gemv/gemm", b, M, N, K, mode});
  // groups of 8 activation rows on the GEMV kernels: every size of the last
  // group (N = 9 .. 16), six and seven groups (N = 48, 56); the wide cases run
  // a tile with groups for the rows after its last full pass
  for (const int b : {8, 16, 32})
    for (const size_t M : Sizes{33, 130})
      for (const size_t K : Sizes{96, 4096})
        for (const size_t N : Sizes{9, 10, 11, 12, 13, 14, 15, 16, 48, 56})
          for (int mode = 0; mode < 2; ++mode)
            list.push_back({"groups", b, M, N, K, mode});
  // the scale rule at exact boundaries inside the kernels (GEMV, groups of 8
  // rows and the GEMM tile)
  for (const int b : {8, 16, 32})
    for (const size_t M : Sizes{5, 32, 70, 130, 257})
      for (const size_t N : Sizes{1, 3, 8, 9, 70})
        for (int rep = 0; rep < 2; ++rep)
          list.push_back({"boundary", b, M, N, 96, -1});
  mf_test::Run(list, 400 + MF_TEST_W, ShapeCase);
  for (const auto& kv : FailureCounts().by)
    printf("  failures in %s: %zu\n", kv.first.c_str(), kv.second);
  return mf_test::Report(
      ("cuda kernels, BSMF" + std::to_string(MF_TEST_W)).c_str());
}
