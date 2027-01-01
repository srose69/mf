// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the dot-product kernels on the CPU: Y = X W^T for BSMF weights W (M rows
// x K) and MF8-A or MF16-A activations X (N tokens x K), exact, rounded once to
// MF16 (static output scale 2^ko) or MF16-A (a scale byte per block of 32
// outputs), or kept as exact 128-bit integers.
//
//   mf::GemmMf16a(w, x, ko)     the MF16-A result (codes and scale bytes);
//                               .Decode() gives the floats
//   mf::GemmMf16(w, x, ko)      the static MF16 result
//   mf::GemmExact(w, x, out)    the exact integers acc Q, M x N
//   mf::Gemm(w, x, out)         any destination (Out); the kernel is chosen
//                               by the formats of the operands among the
//                               built ones
//   mf::Gemm<W, A>(w, x, out)   the kernel of weight format W and activation
//                               format A only
//   mf::SuggestKo(w, x, kind)   an output scale under which no output
//                               saturates
// The choice among the formats is compiled into the calling program: with
// -DMF_WEIGHTS=<format> and -DMF_ACTS=<format> (config.hpp) it holds one kernel
// and no other. GEMV is the same call with one activation row. Results are the
// same bits on every CPU, thread count and kernel, and equal those of
// mf::GemmReference.
#ifndef MF_GEMM_HPP_
#define MF_GEMM_HPP_
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "mf/config.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"
namespace mf {
// ---------------------------------------------------------------- tensors of a
// known format A parsed BSMF tensor of format W (the constructor checks the
// header; the bytes must outlive it).
template <class W>
struct Weights {
  BsmfView view;
  Weights(const uint8_t* bytes, size_t size) : view(ParseBsmf(bytes, size)) {
    if (view.w != W::kWidth || view.b != W::kBlock)
      throw std::invalid_argument("mf::Weights:the tensor is BSMF" +
                                  std::to_string(view.w) + " with blocks of " +
                                  std::to_string(view.b));
  }
  explicit Weights(const std::vector<uint8_t>& bytes)
      : Weights(bytes.data(), bytes.size()) {}
  Weights(const std::vector<uint8_t>&&) = delete;
};
// Parsed activations of format A: mf8a or mf16a.
template <class A>
struct Acts {
  ActView view;
  Acts(const uint8_t* bytes, size_t size) : view(ParseAct(bytes, size)) {
    if (view.w != A::kWidth)
      throw std::invalid_argument("mf::Acts:the tensor is MF" +
                                  std::to_string(view.w) + "-A");
  }
  explicit Acts(const std::vector<uint8_t>& bytes)
      : Acts(bytes.data(), bytes.size()) {}
  Acts(const std::vector<uint8_t>&&) = delete;
};
// ---------------------------------------------------------------- results
// MF16-A output: codes Y[n][m] (N rows of ystride() uint16) and the scale byte
// of every block of 32 outputs (N rows of sstride() bytes).
struct Mf16aResult {
  size_t M = 0, N = 0;
  int ko = 0;
  std::vector<uint16_t> codes;
  std::vector<uint8_t> scales;
  Mf16aResult() = default;
  // Product dimensions: M features per row, N rows (tokens).
  Mf16aResult(size_t M_, size_t N_, int ko_)
      : M(M_),
        N(N_),
        ko(ko_),
        codes(N_ * Mf16aYstride(M_)),
        scales(N_ * Mf16aSstride(M_)) {}
  [[nodiscard]] static Mf16aResult ForShape(size_t rows, size_t cols, int ko) {
    return {cols, rows, ko};
  }
  [[nodiscard]] size_t Ystride() const { return Mf16aYstride(M); }
  [[nodiscard]] size_t Sstride() const { return Mf16aSstride(M); }
  [[nodiscard]] float Value(size_t n, size_t m) const {
    return Mf16aValue(codes[n * Ystride() + m], scales[n * Sstride() + m / 32],
                      ko);
  }
  // the outputs as floats, N x M (token-major); exact, every value of MF16-A is
  // a float
  [[nodiscard]] std::vector<float> Decode() const {
    std::vector<float> y(N * M);
    for (size_t n = 0; n < N; ++n)
      for (size_t m = 0; m < M; ++m) y[n * M + m] = Value(n, m);
    return y;
  }
  // MF16-A buffers for an operation that sets its own output exponent.
  Out MakeOut() {
    Out o;
    o.code = codes.data();
    o.scale = scales.data();
    o.ystride = Ystride();
    o.sstride = Sstride();
    return o;
  }
  Out MakeOut(float t, int kx) {
    Out o = MakeOut();
    Mf16Scales(t, kx, ko, o.mt, o.E);
    return o;
  }
};
// Static MF16 output: codes M x N (index m N + n).
struct Mf16Result {
  size_t M = 0, N = 0;
  int ko = 0;
  std::vector<uint16_t> codes;
  Mf16Result() = default;
  Mf16Result(size_t M_, size_t N_, int ko_)
      : M(M_), N(N_), ko(ko_), codes(M_ * N_) {}
  [[nodiscard]] float Value(size_t n, size_t m) const {
    return Mf16Value(codes[m * N + n], ko);
  }
  [[nodiscard]] std::vector<float> Decode()
      const {  // N x M (token-major), exact
    std::vector<float> y(N * M);
    for (size_t n = 0; n < N; ++n)
      for (size_t m = 0; m < M; ++m) y[n * M + m] = Value(n, m);
    return y;
  }
  Out MakeOut(float t, int kx) {
    Out o;
    o.code = codes.data();
    Mf16Scales(t, kx, ko, o.mt, o.E);
    return o;
  }
};
// ---------------------------------------------------------------- kernels
// The scalar reference kernel: the same results for every format, any block
// size (kernels/reference/gemm.hpp).
void GemmReference(const BsmfView& w, const ActView& x, const Out& out);
namespace detail {
// The CPU kernel of weight format (W, B) and activation format of XW bits (8:
// MF8-A, 16: MF16-A); one instance per built pair, in the library.
template <int kW, int kB, int kXw>
void GemmCpu(const BsmfView& w, const ActView& x, const Out& out);
[[noreturn]] inline void NotBuilt(const BsmfView& w, const ActView& x) {
  throw NotBuiltError("mf::Gemm:BSMF" + std::to_string(w.w) +
                      " with blocks of " + std::to_string(w.b) +
                      (x.w == 16 ? " and MF16-A" : " and MF8-A") +
                      " activations is not in this build or not allowed by "
                      "MF_WEIGHTS / MF_ACTS");
}
}  // namespace detail
// All dot products of the rows of w with the rows of x (same cols) into out:
// the exact values and / or the MF16 or MF16-A codes.
inline void Gemm(const BsmfView& w, const ActView& x, const Out& out) {
  if (w.cols != x.cols)
    throw std::invalid_argument("mf::Gemm:the operands differ in cols");
#define MF_TRY_(W_, B_)                           \
  if constexpr (Allowed(W_, B_))                  \
    if (w.w == (W_) && w.b == (B_)) {             \
      if (x.w == 8) {                             \
        if constexpr (AllowedActs(8)) {           \
          detail::GemmCpu<W_, B_, 8>(w, x, out);  \
          return;                                 \
        }                                         \
      } else {                                    \
        if constexpr (AllowedActs(16)) {          \
          detail::GemmCpu<W_, B_, 16>(w, x, out); \
          return;                                 \
        }                                         \
      }                                           \
    }
  MF_BUILT_WEIGHTS(MF_TRY_)
#undef MF_TRY_
  if (w.b == 8 || w.b == 16 || w.b == 32) detail::NotBuilt(w, x);
  GemmReference(w, x, out);  // other block sizes: the scalar kernel
}
// The kernel of weight format W and activation format A (formats/bsmf<W>.hpp,
// formats/mf8a.hpp) and no other.
template <class W, class A>
void Gemm(const BsmfView& w, const ActView& x, const Out& out) {
  static_assert(
      Built(W::kWidth, W::kBlock) && BuiltActs(A::kWidth),
      "this format is not in the build (CMake options MF_WEIGHTS and MF_ACTS)");
  if (w.w != W::kWidth || w.b != W::kBlock || x.w != A::kWidth)
    throw std::invalid_argument("mf::Gemm:the tensors are of other formats");
  if (w.cols != x.cols)
    throw std::invalid_argument("mf::Gemm:the operands differ in cols");
  detail::GemmCpu<W::kWidth, W::kBlock, A::kWidth>(w, x, out);
}
template <class W, class A>
void Gemm(const Weights<W>& w, const Acts<A>& x, const Out& out) {
  Gemm<W, A>(w.view, x.view, out);
}

// ---------------------------------------------------------------- MF weights
// The scalar reference kernel of MFW weights (kernels/reference/mfw.hpp).
void GemmMfwReference(const MfwView& w, const ActView& x, const Out& out);
namespace detail {
// The CPU kernel of MFW weights of width kW and activations of kXw bits (8:
// MF8-A, 16: MF16-A); one instance per built pair, in the library.
template <int kW, int kXw>
void GemmMfwCpu(const MfwView& w, const ActView& x, const Out& out);
// The same for the format of the activations of `x` among the built ones.
template <int kW>
void GemmMfwWidth(const MfwView& w, const ActView& x, const Out& out) {
  if (x.w == 8) {
    if constexpr (AllowedActs(8)) {
      GemmMfwCpu<kW, 8>(w, x, out);
      return;
    }
  } else {
    if constexpr (AllowedActs(16)) {
      GemmMfwCpu<kW, 16>(w, x, out);
      return;
    }
  }
  throw NotBuiltError("mf::GemmMfw:MF" + std::to_string(w.w) + " weights and " +
                      (x.w == 16 ? "MF16-A" : "MF8-A") +
                      " activations are not in this build or not allowed by "
                      "MF_ACTS");
}
}  // namespace detail
// All dot products of the rows of the MFW weights `w` (mfw.hpp) with the rows
// of x (same cols) into out: the exact values and / or the MF16 or MF16-A
// codes. The scale of the output has no significand: out.mt is 1 and out.E
// MfwScales(w.exponent, x.Exponent(), ko). The kernel is chosen by the width of
// the weights and the format of the activations: the AVX2 kernel for weights in
// layout kDword (kernels/cpu/entry.hpp), the scalar reference otherwise.
inline void GemmMfw(const MfwView& w, const ActView& x, const Out& out) {
  if (w.cols != x.cols)
    throw std::invalid_argument("mf::GemmMfw:the operands differ in cols");
  switch (w.w) {
    case 4:
      detail::GemmMfwWidth<4>(w, x, out);
      break;
    case 6:
      detail::GemmMfwWidth<6>(w, x, out);
      break;
    case 8:
      detail::GemmMfwWidth<8>(w, x, out);
      break;
    default:
      detail::GemmMfwWidth<16>(w, x, out);
      break;
  }
}

// Exact results acc Q (128-bit integers), M x N (index m N + n).
inline void GemmExact(const BsmfView& w, const ActView& x, i128* out) {
  Out o;
  o.exact = out;
  Gemm(w, x, o);
}
// MF16-U codes with the output scale 2^ko, M x N: one rounding of the exact
// result.
inline void GemmMf16(const BsmfView& w, const ActView& x, int ko,
                     uint16_t* codes) {
  Out o;
  o.code = codes;
  Mf16Scales(w.t, x.Exponent(), ko, o.mt, o.E);
  Gemm(w, x, o);
}
inline Mf16Result GemmMf16(const BsmfView& w, const ActView& x, int ko) {
  Mf16Result r(w.rows, x.rows, ko);
  Gemm(w, x, r.MakeOut(w.t, x.Exponent()));
  return r;
}
// MF16-A: codes Y[n][m] (N rows of Mf16aYstride(M) uint16) and the scale bytes
// (N rows of Mf16aSstride(M) bytes); the exact results acc Q (M x N) on
// request.
inline void GemmMf16a(const BsmfView& w, const ActView& x, int ko,
                      uint16_t* codes, uint8_t* scales, i128* exact = nullptr) {
  Out o;
  o.code = codes;
  o.scale = scales;
  o.exact = exact;
  o.ystride = Mf16aYstride(w.rows);
  o.sstride = Mf16aSstride(w.rows);
  Mf16Scales(w.t, x.Exponent(), ko, o.mt, o.E);
  Gemm(w, x, o);
}
inline Mf16aResult GemmMf16a(const BsmfView& w, const ActView& x, int ko) {
  Mf16aResult r(w.rows, x.rows, ko);
  Gemm(w, x, r.MakeOut(w.t, x.Exponent()));
  return r;
}
inline Mf16aResult GemmMf16a(const MfwView& w, const ActView& x, int ko) {
  Mf16aResult r(w.rows, x.rows, ko);
  Out out = r.MakeOut();
  out.mt = 1;
  out.E = MfwScales(w.exponent, x.Exponent(), ko);
  GemmMfw(w, x, out);
  return r;
}
template <class W, class A>
Mf16aResult GemmMf16a(const Weights<W>& w, const Acts<A>& x, int ko) {
  Mf16aResult r(w.view.rows, x.view.rows, ko);
  Gemm<W, A>(w.view, x.view, r.MakeOut(w.view.t, x.view.Exponent()));
  return r;
}
template <class W, class A>
Mf16Result GemmMf16(const Weights<W>& w, const Acts<A>& x, int ko) {
  Mf16Result r(w.view.rows, x.view.rows, ko);
  Gemm<W, A>(w.view, x.view, r.MakeOut(w.view.t, x.view.Exponent()));
  return r;
}
// The smallest output scale 2^ko under which no output of the product
// saturates, from the bound |y| <= max |w| * max_n sum_k |x_nk| against the
// largest value of the output format (MF16-A: 48126 15 2^(ko - 1), MF16: 48126
// 2^(ko - 13)). The outputs of a real product lie well below the bound: MF16-A
// keeps the full precision of MF16 down to 2^-15 of the largest value (its
// scale bytes), MF16 has the constant step 2^(ko - 13). The largest |w| of a
// weight tensor as the integer max K T Q over its rows; it depends on the
// weights alone, so a layer computes it once.
inline double WeightBound(const BsmfView& w) {
  const double kmax = w.lattice.Top();
  double wmax = 0;
  std::vector<uint8_t> kap(w.Nblk());
  for (size_t r = 0; r < w.rows; ++r) {
    RelcodesRow(w, r, kap.data());
    const int32_t tm = std::accumulate(
        kap.begin(), kap.end(), 0,
        [&](int32_t m, uint8_t k) { return std::max(m, w.T[k]); });
    wmax = std::max(wmax, kmax * double(tm) * double(kQ.q[w.rowcode[r]]));
  }
  return wmax;
}
// The largest sum over a row of the activations of |K| mu 2^x, the integers of
// the elements, over the rows of x.
inline double ActivationL1(const ActView& x) {
  const Lut lut = MakeLut(8);
  double xl1 = 0;
  for (size_t n = 0; n < x.rows; ++n) {
    double l1 = 0;
    for (size_t k = 0; k < x.cols; ++k) {
      const uint32_t c = x.Code(n, k);
      const double kx =
          x.w == 16 ? double(Mf16K(c & 0x7FFFu)) : double(std::abs(lut.v[c]));
      l1 += kx * double(Mf8aMm(x.scale[n * x.sstride + k / 32]));
    }
    xl1 = std::max(xl1, l1);
  }
  return xl1;
}
// SuggestKo from the bounds of the operands: WeightBound of the weights with
// their scale t, ActivationL1 of the activations with their exponent
// (ActView::Exponent).
// The output scale under which a result of magnitude up to `bound` does not
// saturate: 0 for no bound.
inline int KoOfBound(double bound, Output kind) {
  if (!(bound > 0) || !std::isfinite(bound)) return 0;
  const double top =
      kind == Output::kMf16a
          ? double(kMf16Kmax) * 15 / 2
          : double(kMf16Kmax) / 8192;  // the largest value at ko = 0
  return int(std::ceil(std::log2(bound / top)));
}
inline int SuggestKo(double weight_max, float t, double activation_l1_max,
                     int exponent, Output kind) {
  return KoOfBound(weight_max * std::fabs(double(t)) / 256 *
                       std::ldexp(activation_l1_max, exponent - 5) *
                       (1 + 0x1p-20),
                   kind);
}
inline int SuggestKo(const BsmfView& w, const ActView& x, Output kind) {
  return SuggestKo(WeightBound(w), w.t, ActivationL1(x), x.Exponent(), kind);
}
// The same for MFW weights: the largest weight is the top node of the lattice.
inline int SuggestKo(const MfwView& w, double activation_l1_max, int exponent,
                     Output kind) {
  return KoOfBound(std::ldexp(double(w.lattice.Top()) * activation_l1_max,
                              w.exponent + exponent - 5) *
                       (1 + 0x1p-20),
                   kind);
}
inline int SuggestKo(const MfwView& w, const ActView& x, Output kind) {
  return SuggestKo(w, ActivationL1(x), x.Exponent(), kind);
}
}  // namespace mf
#endif  // MF_GEMM_HPP_
