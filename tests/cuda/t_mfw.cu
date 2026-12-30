// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The CUDA kernels of the MF weights without blocks (mf/formats/mfw.hpp) of
// every width (4, 6, 8, 16) and both profiles, with MF8-A and MF16-A
// activations, against the scalar reference (kernels/reference/mfw.hpp):
// bit-identical exact results (128 bit), MF16 codes, and the MF16-A output
// (codes and scale bytes of the blocks of 32 outputs, padding included). The
// GEMM tile runs at every N, in both layouts of the weights (the upload
// permutes layout kDword), and cut into pieces of 64 weight rows and 64
// activation rows (each a product of its own at a 64-bit pointer). The
// operands include the worst cases of the accumulators: every element at the
// top node with the largest scale byte, on rows of 2^20 elements. The cases run
// in parallel host threads (support/harness.hpp), each with its own stream.
// Run on one device: CUDA_VISIBLE_DEVICES=<id>.
//
//   cuda_t_mfw [shape=<tag>] [width=<4|6|8|16>] [profile=<u|q>] [acts=<8|16>]
#include <cstdio>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>

#include "kernels/reference/mfw.hpp"
#include "mf/cuda.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"

using namespace mf;
static_assert(!std::is_copy_constructible_v<cuda::DeviceMfw> &&
                  !std::is_copy_assignable_v<cuda::DeviceMfw>,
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

// The product on the stream of the thread, synchronized.
void Run(const cuda::DeviceMfw& w, const cuda::DeviceActs& x, int ko,
         cuda::DeviceResult& y, cuda::Options o = {}) {
  o.stream = Stream();
  cuda::Gemm(w, x, ko, y, o);
  MF_CUDA_CHECK(cudaStreamSynchronize(o.stream));
}

// An index limit that cuts a product into pieces of 64 weight rows and 64
// activation rows (the smallest the library takes): 64 of the longest row, and
// the rows after the last one that the kernels read (the padding of the last
// group of 32 rows).
uint64_t SmallLimit(const cuda::DeviceMfw& dw, const cuda::DeviceActs& dx,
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

// What a product of the shape is run with.
struct Case {
  const char* tag;
  int w, xw;
  bool q;
  size_t M, N, K;
  int mode;
  int layout;
};

// The text that names a case in a failure.
std::string Name(const Case& c) {
  char text[160];
  static_cast<void>(std::snprintf(
      text, sizeof text,
      "%s MF%d%s x MF%d-A M=%zu N=%zu K=%zu mode=%d layout=%d", c.tag, c.w,
      c.q ? "-Q" : "-U", c.xw, c.M, c.N, c.K, c.mode, c.layout));
  return text;
}

// Runs the product of the operands with every output and compares it with the
// reference: the static MF16 codes with the exact values, and the MF16-A codes
// and scale bytes with the exact values, each in one piece and in pieces of 64.
void Check(const Case& c, const MfwView& A, const ActView& X, int ko) {
  const size_t M = c.M, N = c.N;
  const size_t ys = Mf16aYstride(M), ss = Mf16aSstride(M);
  const int e = MfwScales(A.exponent, X.Exponent(), ko);
  std::vector<i128> want(M * N), want_a(M * N, 5);
  std::vector<uint16_t> want_codes(M * N), want_a_codes(N * ys, 0xABCD);
  std::vector<uint8_t> want_scales(N * ss, 0xAB);
  {
    Out o;
    o.exact = want.data();
    o.code = want_codes.data();
    o.mt = 1;
    o.E = e;
    reference::GemmMfw(A, X, o);
  }
  {
    Out o;
    o.exact = want_a.data();
    o.code = want_a_codes.data();
    o.scale = want_scales.data();
    o.ystride = ys;
    o.sstride = ss;
    o.mt = 1;
    o.E = e;
    reference::GemmMfw(A, X, o);
  }
  const cuda::DeviceMfw dw(A);
  const cuda::DeviceActs dx(X);
  cuda::DeviceResult dy(dw, dx, Output::kMf16, true);
  cuda::DeviceResult da(dw, dx, Output::kMf16a, true);
  for (const bool pieces : {false, true}) {
    cuda::Options options;
    if (pieces) options.index_limit = SmallLimit(dw, dx, da);
    const char* kind = pieces ? "pieces" : "whole";
    Fill(dy);
    Run(dw, dx, ko, dy, options);
    std::vector<i128> got;
    std::vector<uint16_t> got_codes;
    bool ok = true;
    try {
      got = cuda::DownloadExact(dy);
      got_codes = cuda::DownloadMf16(dy).codes;
    } catch (const std::runtime_error& ex) {
      mf_test::Fail("%s", ex.what());
      ok = false;
    }
    ok = ok && got == want && got_codes == want_codes;
    MF_EXPECT(ok, "MF16 out, %s: %s (exact %s, codes %s)", kind,
              Name(c).c_str(), got == want ? "ok" : "differ",
              got_codes == want_codes ? "ok" : "differ");
    if (!ok) Failed(std::string(c.tag) + " MF16 " + kind);
    Fill(da);
    Run(dw, dx, ko, da, options);
    std::vector<i128> got_a;
    std::vector<uint16_t> got_a_codes;
    std::vector<uint8_t> got_scales;
    ok = true;
    try {
      got_a = cuda::DownloadExact(da);
      Mf16aResult r = cuda::DownloadMf16a(da);
      got_a_codes = std::move(r.codes);
      got_scales = std::move(r.scales);
    } catch (const std::runtime_error& ex) {
      mf_test::Fail("%s", ex.what());
      ok = false;
    }
    ok = ok && got_a == want_a && got_a_codes == want_a_codes &&
         got_scales == want_scales;
    MF_EXPECT(ok, "MF16-A out, %s: %s (exact %s, codes %s, scales %s)", kind,
              Name(c).c_str(), got_a == want_a ? "ok" : "differ",
              got_a_codes == want_a_codes ? "ok" : "differ",
              got_scales == want_scales ? "ok" : "differ");
    if (!ok) Failed(std::string(c.tag) + " MF16-A " + kind);
  }
}

// Draws the operands of a case and checks the product. Mode 0: random codes
// and scale bytes; 1: activations at the top node with the corner scale bytes;
// 2: every element of both operands at the top node, the largest scale byte;
// 3: the same with random signs.
void RunOne(std::mt19937& g, const Case& c) {
  const std::vector<int32_t> steps =
      c.q ? RandomMfwSteps(g, c.w, c.mode >= 2) : std::vector<int32_t>{};
  const Layout layout = c.layout != 0 ? Layout::kDword : Layout::kLane;
  auto da = RandomMfw(g, c.M, c.K, c.w, int(g() % 11) - 5, layout,
                      c.q ? steps.data() : nullptr);
  auto dx = RandomAct(g, c.N, c.K, int(g() % 5) - 2, c.mode > 0, c.xw);
  if (c.mode >= 2) {
    SaturateMfw(da, c.mode == 3, g);
    SaturateAct(dx, c.mode == 3, g);
  }
  const MfwView A = ParseMfw(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  Check(c, A, X, int(g() % 7) - 3);
}

// The cases to run (command line): a case that is not wanted is skipped before
// it draws its data, so the others see the same data as in a full run.
struct Selection {
  std::string shape;
  int width = 0;
  int profile = -1;
  int acts = 0;
};

// Returns the selection of the command line, which main fills in.
Selection& Selected() {
  static Selection selection;
  return selection;
}

// Returns the number in the text `text`.
int Number(const std::string& text) {
  return static_cast<int>(std::strtol(text.c_str(), nullptr, 10));
}

struct Shape {
  const char* tag;
  size_t M, N, K;
  int mode;
};

void ShapeCase(const Shape& s, std::mt19937& g) {
  const Selection& selection = Selected();
  if (!selection.shape.empty() && selection.shape != s.tag) return;
  for (const int w : {4, 6, 8, 16}) {
    for (const int xw : {8, 16}) {
      for (const bool q : {false, true}) {
        const bool wanted =
            (selection.width == 0 || selection.width == w) &&
            (selection.profile < 0 || selection.profile == int(q)) &&
            (selection.acts == 0 || selection.acts == xw);
        if (!wanted) continue;
        const Case c = {s.tag, w, xw, q, s.M, s.N, s.K, s.mode, int(g() & 1)};
        RunOne(g, c);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Selection& selection = Selected();
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("shape=", 0) == 0)
      selection.shape = a.substr(6);
    else if (a.rfind("width=", 0) == 0)
      selection.width = Number(a.substr(6));
    else if (a == "profile=u" || a == "profile=q")
      selection.profile = a == "profile=q";
    else if (a == "acts=8" || a == "acts=16")
      selection.acts = Number(a.substr(5));
    else {
      static_cast<void>(
          std::fprintf(stderr,
                       "usage: cuda_t_mfw [shape=<tag>] [width=<4|6|8|16>] "
                       "[profile=<u|q>] [acts=<8|16>]\n"));
      return 2;
    }
  }
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  static_cast<void>(std::printf("device: %s\n", p.name));
  std::vector<Shape> list;  // The long rows first: the parallel loop takes the
                            // cases in order.
  // The longest rows (2^20 elements), saturated: the sums of a row at their
  // bound.
  for (const size_t N : Sizes{1, 8})
    for (int mode = 2; mode < 4; ++mode)
      list.push_back({"xlong", 3, N, size_t{1} << 20, mode});
  // Long rows, saturated operands included.
  for (const size_t M : Sizes{5, 64})
    for (const size_t K : Sizes{16384, 32768})
      for (const size_t N : Sizes{1, 3, 40})
        for (int mode = 0; mode < 4; ++mode)
          list.push_back({"long", M, N, K, mode});
  // N of at least 64, random, extreme and saturated operands.
  for (const size_t M : Sizes{5, 33, 130, 257})
    for (const size_t K : Sizes{32, 96, 544, 4096})
      for (const size_t N : Sizes{64, 65, 128, 131, 300})
        for (int mode = 0; mode < 4; ++mode)
          if (K <= 544 || M <= 33) list.push_back({"wide", M, N, K, mode});
  // Every size of a group of rows and of the last chunk, few tokens.
  for (const size_t M : Sizes{1, 7, 31, 32, 33, 64, 97, 1000})
    for (const size_t K : Sizes{32, 96, 256, 1024, 4096})
      for (const size_t N : Sizes{1, 2, 3, 5, 8, 9, 33, 70})
        for (int mode = 0; mode < 2; ++mode)
          list.push_back({"small", M, N, K, mode});
  mf_test::Run(list, 4000, ShapeCase);
  for (const auto& kv : FailureCounts().by) {
    static_cast<void>(
        std::printf("  failures in %s: %zu\n", kv.first.c_str(), kv.second));
  }
  return mf_test::Report("cuda kernels, MF weights");
}
