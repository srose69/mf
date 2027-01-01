// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the encoders of BSMF weights and MF8-A and MF16-A activations
// (mf/encode.hpp). The BSMF encoder repeats the double arithmetic of
// tests/reference/bsmf_bytes.py operation by operation, and its sums of squared
// errors are numpy's: the pairwise sum of float64 values (blocks of 8
// accumulators up to 128 values, halves at multiples of 8 above), over a block
// for the choice of its code and over the whole tensor for the choice of q. So
// the bytes are the same for the same doubles, also where two candidates come
// within a rounding of each other.
#include "mf/encode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace mf {
namespace {
// numpy's sum of n float64 values v(lo) .. v(lo + n - 1) (pairwise_sum in
// numpy/_core/src/umath/loops_utils.h.src); the values here are never negative,
// so the start of a short run (-0.0) and the identity of the reduction (0.0) do
// not change a bit.
template <class F>
double Pairwise(const F& v, size_t lo, size_t n) {
  if (n < 8) {
    double r = -0.0;
    for (size_t i = 0; i < n; ++i) r += v(lo + i);
    return r;
  }
  if (n <= 128) {
    double r[8];
    for (size_t j = 0; j < 8; ++j) r[j] = v(lo + j);
    size_t i = 8;
    for (; i < n - n % 8; i += 8)
      for (size_t j = 0; j < 8; ++j) r[j] += v(lo + i + j);
    double res =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += v(lo + i);
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return Pairwise(v, lo, n2) + Pairwise(v, lo + n2, n - n2);
}
// The same sum with the two halves of the upper levels computed in parallel
// (the tree, and so every bit, is that of pairwise).
template <class F>
double PairwiseTasks(const F& v, size_t lo, size_t n, int depth) {
  if (n < (size_t(1) << 16) || depth == 0) return Pairwise(v, lo, n);
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  double a = 0, b = 0;
#ifdef _OPENMP
#pragma omp task shared(a, v)
#endif
  a = PairwiseTasks(v, lo, n2, depth - 1);
  b = PairwiseTasks(v, lo + n2, n - n2, depth - 1);
#ifdef _OPENMP
#pragma omp taskwait
#endif
  return a + b;
}
template <class F>
double PairwiseParallel(const F& v, size_t n) {
  double r = 0;
#ifdef _OPENMP
#pragma omp parallel
#pragma omp single
#endif
  r = PairwiseTasks(v, 0, n, 12);
  return r;
}
// Index of the nearest node: the number of midpoints below y
// (numpy.searchsorted, side "left"), so a value on a midpoint goes to the
// smaller node.
inline size_t Nearest(const double* mid, size_t nmid, double y) {
  return size_t(std::lower_bound(mid, mid + nmid, y) - mid);
}
void CheckFinite(const double* x, size_t n, const char* what) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(x[i]))
      throw std::invalid_argument(std::string(what) +
                                  ": non-finite value at index " +
                                  std::to_string(i));
}
void PutU32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
std::vector<double> Widen(const float* x, size_t n) { return {x, x + n}; }
// The bytes of a tensor: its header, then zeros up to `size`. The header is
// written outside the vector, which never starts empty.
std::vector<uint8_t> WithHeader(const uint8_t* head, size_t head_size,
                                size_t size) {
  std::vector<uint8_t> d(head, head + head_size);
  d.resize(size, 0);
  return d;
}
size_t Product(size_t a, size_t b, const char* what) {
  size_t r;
  if (__builtin_mul_overflow(a, b, &r))
    throw std::invalid_argument(std::string(what) +
                                ": the tensor is too large");
  return r;
}
}  // namespace

namespace {
// The squared error of the BSMF encoding of the `sample` (rows x cols) with the
// steps of profile Q, in the units of the sample.
double SampleError(const std::vector<double>& sample, size_t rows, size_t cols,
                   int width, int block, const std::vector<uint8_t>& steps) {
  BsmfOptions options;
  options.layout = Layout::kDword;
  options.steps = steps.data();
  const std::vector<uint8_t> bytes =
      EncodeBsmf(sample.data(), rows, cols, width, block, options);
  std::vector<float> decoded(sample.size());
  DecodeBsmf(ParseBsmf(bytes.data(), bytes.size()), decoded.data());
  double error = 0;
  for (size_t i = 0; i < sample.size(); ++i) {
    const double d = sample[i] - double(decoded[i]);
    error += d * d;
  }
  return error;
}
// Whether a table of steps stays within the largest lattice integer that the
// kernels take.
bool StepsFit(const std::vector<uint8_t>& steps, int width) {
  int sum = 0;
  // cppcheck-suppress useStlAlgorithm
  for (const uint8_t s : steps) sum += s;
  return kR(width) * sum - steps.back() <= MaxElement(width);
}
// The steps of profile Q for the weights: a coordinate search over integer
// steps from the steps of profile U, moves of 1 and 2 in either direction in
// one range at a time, every move that lowers the squared error of the encoding
// of a sample of the weights (the first 32 rows and 512 columns) is kept, until
// a pass gives none.
std::vector<uint8_t> FitSteps(const double* W, size_t rows, size_t cols,
                              int width, int block) {
  const size_t sample_rows = std::min<size_t>(rows, 32),
               sample_cols = std::max<size_t>(
                   size_t(block),
                   std::min<size_t>(cols, 512) / size_t(block) * size_t(block));
  std::vector<double> sample(sample_rows * sample_cols);
  for (size_t r = 0; r < sample_rows; ++r)
    std::copy(W + r * cols, W + r * cols + sample_cols,
              sample.begin() + std::ptrdiff_t(r * sample_cols));
  std::vector<uint8_t> best(size_t(kH(width)));
  StepsU(width, best.data());
  double best_error =
      SampleError(sample, sample_rows, sample_cols, width, block, best);
  for (int pass = 0; pass < 6; ++pass) {
    bool improved = false;
    for (size_t g = 0; g < best.size(); ++g) {
      for (const int move : {-2, -1, 1, 2}) {
        const int step = int(best[g]) + move;
        if (step < 1 || step > 255) continue;
        std::vector<uint8_t> candidate = best;
        candidate[g] = uint8_t(step);
        if (!StepsFit(candidate, width)) continue;
        const double error = SampleError(sample, sample_rows, sample_cols,
                                         width, block, candidate);
        if (error < best_error) {
          best_error = error;
          best = candidate;
          improved = true;
        }
      }
    }
    if (!improved) break;
  }
  return best;
}
}  // namespace

std::vector<uint8_t> EncodeBsmf(const double* W, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options) {
  if (width != 4 && width != 6 && width != 8)
    throw std::invalid_argument("EncodeBsmf: the width is 4, 6 or 8");
  if ((block != 8 && block != 16 && block != 32) || cols % size_t(block))
    throw std::invalid_argument(
        "EncodeBsmf: the block size is 8, 16 or 32 and divides cols");
  if (rows == 0 || cols == 0 || rows > 0xFFFFFFFFu)
    throw std::invalid_argument("EncodeBsmf: rows and cols must be positive");
  if (cols > kMaxCols)
    throw std::invalid_argument("EncodeBsmf: a row of more than 2^20 elements");
  const size_t n = Product(rows, cols, "EncodeBsmf"), b = size_t(block),
               nb = cols / b;
  CheckFinite(W, n, "EncodeBsmf");
  // element nodes and their midpoints: profile U, or the lattice of the given
  // steps
  std::vector<uint8_t> fitted;
  const uint8_t* steps = options.steps;
  if (steps == nullptr && options.profile == Profile::kQ) {
    fitted = FitSteps(W, rows, cols, width, block);
    steps = fitted.data();
  }
  const Profile profile = steps ? Profile::kQ : Profile::kU;
  const ElementLattice lattice =
      steps ? MakeLattice(width, steps) : MakeLatticeU(width);
  const size_t nk = size_t(1) << (width - 1);
  std::vector<double> node(nk), mid(nk - 1);
  for (size_t m = 0; m < nk; ++m) node[m] = double(lattice.k[m]);
  for (size_t m = 0; m + 1 < nk; ++m) mid[m] = (node[m + 1] + node[m]) / 2;
  const double top = node[nk - 1];
  // block maxima over the top node and the row scales (bsmf_bytes.encode:
  // block_ideal * 6.0 / top, row_floor, the float32 t, the ceil code on the
  // lattice Q)
  std::vector<double> ideal(rows * nb), Rrow(rows);
  for (size_t r = 0; r < rows; ++r) {
    double rm = 0;
    for (size_t j = 0; j < nb; ++j) {
      double am = 0;
      for (size_t k = 0; k < b; ++k)
        am = std::max(am, std::fabs(W[r * cols + j * b + k]));
      const double v = ((am / 6.0) * 6.0) / top;
      ideal[r * nb + j] = v;
      rm = std::max(rm, v);
    }
    Rrow[r] = rm;
  }
  double pmin = std::numeric_limits<double>::infinity();
  bool any = false;
  for (const double v : Rrow)
    if (v > 0) {
      any = true;
      pmin = std::min(pmin, v);
    }
  double rmax = 0;
  for (double& v : Rrow) {
    if (!(v > 0)) v = any ? pmin : 1.0;
    rmax = std::max(rmax, v);
  }
  double scale[256];
  for (int i = 0; i < 256; ++i) scale[i] = double(kQ.q[i]);
  const float t = float(rmax / scale[255]);
  if (!(t > 0) || !std::isfinite(t))
    throw std::invalid_argument(
        "BSMF tensor scale is outside the positive finite float32 range");
  const double t64 = double(t);
  std::vector<uint8_t> crow(rows);
  std::vector<double> Rhat(rows);
  for (size_t r = 0; r < rows; ++r) {
    const size_t c = std::min<size_t>(
        255,
        size_t(std::lower_bound(scale, scale + 256, Rrow[r] / t64) - scale));
    crow[r] = uint8_t(c);
    Rhat[r] = scale[c] * t64;
  }
  // the range q (3 .. 16) and the relative code of every block with the
  // smallest squared error (bsmf.rel_codes, policy "opt"; ties: the smaller q,
  // the smaller code)
  std::vector<uint8_t> kq(rows * nb), kbest(rows * nb);
  std::vector<double> S(rows * 16);
  double ebest = 0;
  int qbest = 0;
  for (int q = 3; q <= 16; ++q) {
    int32_t T[16];
    RelTable(q, T);
    for (size_t r = 0; r < rows; ++r)
      for (int k = 0; k < 16; ++k)
        S[r * 16 + size_t(k)] = (Rhat[r] * double(T[k])) / 256;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; r < rows; ++r) {
      for (size_t j = 0; j < nb; ++j) {
        const double* a = W + r * cols + j * b;
        double best = std::numeric_limits<double>::infinity();
        uint8_t kb = 0;
        for (int k = 0; k < 16; ++k) {
          const double s = S[r * 16 + size_t(k)];
          const double err = Pairwise(
              [&](size_t e) {
                const double A = std::fabs(a[e]),
                             d = A -
                                 node[Nearest(mid.data(), nk - 1, A / s)] * s;
                return d * d;
              },
              0, b);
          if (err < best) {
            best = err;
            kb = uint8_t(k);
          }
        }
        kq[r * nb + j] = kb;
      }
    }
    const double e = PairwiseParallel(
        [&](size_t i) {
          const size_t r = i / cols, c = i % cols;
          const double s = S[r * 16 + kq[r * nb + c / b]], A = std::fabs(W[i]);
          const double d = A - node[Nearest(mid.data(), nk - 1, A / s)] * s;
          return d * d;
        },
        n);
    if (q == 3 || e < ebest) {
      ebest = e;
      qbest = q;
      kbest.swap(kq);
      kq.resize(rows * nb);
    }
  }
  // the bytes (bsmf.hpp): header, row codes, relative codes, elements; the
  // geometry places every code
  const BsmfGeometry geometry(width, block, rows, cols, profile,
                              options.layout);
  std::vector<uint8_t> d = BlankBsmf(geometry, qbest, t, steps);
  std::memcpy(d.data() + geometry.rowcode_offset, crow.data(), rows);
  int32_t T[16];
  RelTable(qbest, T);
  uint8_t* rel = d.data() + geometry.relcode_offset;
  uint8_t* el = d.data() + geometry.elem_offset;
  // every byte of the relative codes and of the elements belongs to one row, so
  // the rows can be written in parallel
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < nb; ++j)
      geometry.WriteRel(rel, r, j, kbest[r * nb + j]);
    for (size_t c = 0; c < cols; ++c) {
      const double w = W[r * cols + c],
                   s = (Rhat[r] * double(T[kbest[r * nb + c / b]])) / 256.0;
      const size_t idx =
          Nearest(mid.data(), nk - 1, std::fabs(w) / (s > 0 ? s : 1.0));
      const uint32_t code =
          uint32_t(idx) |
          ((std::signbit(w) && w != 0) ? 1u << (width - 1) : 0u);
      geometry.WriteCode(el, r, c, code);
    }
  }
  return d;
}
std::vector<uint8_t> EncodeBsmf(const float* w, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options) {
  return EncodeBsmf(Widen(w, Product(rows, cols, "EncodeBsmf")).data(), rows,
                    cols, width, block, options);
}

namespace {
// The nodes of MF8-U and their midpoints.
struct Mf8Nodes {
  double node[128] = {}, mid[127] = {};
  Mf8Nodes() {
    for (int m = 0; m < 128; ++m) node[m] = ElementK(8, uint32_t(m));
    for (int m = 0; m < 127; ++m) mid[m] = (node[m] + node[m + 1]) / 2;
  }
};
int CeilLog2(double r) {
  int e;
  const double f = std::frexp(r, &e);
  return f == 0.5 ? e - 1 : e;
}
// The header and the zeroed bytes of an activation tensor of w-bit codes (8:
// MF8-A, 16: MF16-A) with a scale byte per block of 32.
std::vector<uint8_t> ActHeader(size_t rows, size_t cols, int w, int kx,
                               const char* who) {
  const std::string name(who);
  if (rows == 0 || cols == 0 || rows > 0xFFFFFFFFu)
    throw std::invalid_argument(name + ": rows and cols must be positive");
  if (cols > kMaxCols)
    throw std::invalid_argument(name + ": a row of more than 2^20 elements");
  if (kx < -32768 || kx > 32767)
    throw std::invalid_argument(name + ": the exponent kx is a 16-bit integer");
  const size_t st = Align16(cols * size_t(w / 8)), sst = Align16(cols / 32);
  std::array<uint8_t, 16> head{'M', 'F', 'A', 'C', uint8_t(w), 1};
  const int16_t k16 = int16_t(kx);
  std::memcpy(head.data() + 6, &k16, 2);
  PutU32(head.data() + 8, uint32_t(rows));
  PutU32(head.data() + 12, uint32_t(cols));
  return WithHeader(head.data(), head.size(), head.size() + (st + sst) * rows);
}
}  // namespace

// The scale of a block is the smallest mu 2^x (mu = 8..15) not below amax / 182
// 2^-kx 32 (nothing clips; mu = 16 carries into x + 1); kx puts the smallest
// nonzero block at x = 0; x is clamped to 0..15; a zero block gets byte 0.
// Elements: y = |v| 32 / (mu 2^(x + kx)) against the midpoints of K.
namespace {
// The encoder with the exponent kx of the tensor, given or (auto) the one that
// puts the smallest nonzero block at x = 0.
std::vector<uint8_t> EncodeMf8aKx(const double* x, size_t rows, size_t cols,
                                  bool automatic, int kx_given) {
  if (cols % 32)
    throw std::invalid_argument("EncodeMf8a: MF8-A needs cols % 32 == 0");
  const size_t n = Product(rows, cols, "EncodeMf8a");
  CheckFinite(x, n, "EncodeMf8a");
  const size_t nblk = cols / 32, st = Align16(cols), sst = Align16(nblk);
  std::vector<double> q(rows * nblk);
  double qmin = 0;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      double am = 0;
      for (size_t k = 0; k < 32; ++k)
        am = std::max(am, std::fabs(x[i * cols + 32 * j + k]));
      q[i * nblk + j] = am * 32.0 / 182.0;
      if (am > 0 && (qmin == 0 || q[i * nblk + j] < qmin))
        qmin = q[i * nblk + j];
    }
  const int kx = automatic ? (qmin > 0 ? CeilLog2(qmin / 8.0) : 0) : kx_given;
  std::vector<uint8_t> d = ActHeader(rows, cols, 8, kx, "EncodeMf8a");
  static const Mf8Nodes kK;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      int mu = 8, xe = 0;
      if (q[i * nblk + j] > 0) {
        const double rr = std::ldexp(q[i * nblk + j], -kx);
        if (rr > 8) {
          int e;
          std::frexp(rr, &e);
          xe = std::max(0, e - 4);
          mu = int(std::ceil(std::ldexp(rr, -xe)));
          if (mu > 15) {
            mu = 8;
            ++xe;
          }
          if (mu < 8) mu = 8;
          if (xe > 15) {
            xe = 15;
            mu = 15;
          }
        }
      }
      d[16 + st * rows + i * sst + j] = uint8_t(8 * xe + (mu - 8));
      const double s = std::ldexp(double(mu), xe + kx);
      for (size_t k = 0; k < 32; ++k) {
        const double v = x[i * cols + 32 * j + k], y = std::fabs(v) * 32.0 / s;
        const int m = int(Nearest(kK.mid, 127, y));
        d[16 + i * st + 32 * j + k] =
            uint8_t(m | ((v < 0 && m > 0) ? 0x80 : 0));
      }
    }
  return d;
}
}  // namespace
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols) {
  return EncodeMf8aKx(x, rows, cols, true, 0);
}
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols,
                                int kx) {
  return EncodeMf8aKx(x, rows, cols, false, kx);
}
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols) {
  return EncodeMf8a(Widen(x, Product(rows, cols, "EncodeMf8a")).data(), rows,
                    cols);
}
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols,
                                int kx) {
  return EncodeMf8a(Widen(x, Product(rows, cols, "EncodeMf8a")).data(), rows,
                    cols, kx);
}

// MF16-A: a value is (+/-) K16(m) mu 2^x 2^(kx - 16). The block scale and the
// codes follow the rule of the MF16-A output of a product (formats/mf16a.hpp),
// on the exact binary value of the elements: v = mant 2^ex is the position num
// 2^E on the static lattice of MF16 (E = ex + 13 - kx), the byte of a block is
// the smallest scale that clips nothing (Mf16aNeed, the maximum over the
// elements), and the code the nearest node, ties toward the smaller magnitude
// (Mf16aCode). So an output of a product re-read as activations is its own
// encoding. Blocks below the byte 0 take it, blocks above the largest scale
// saturate (byte 127); kx is given, or (auto) the smallest one that puts every
// nonzero block at the byte 0 or above.
namespace {
struct Exact {
  int64_t mant;
  int e;
};  // v = mant 2^e, |mant| < 2^53
Exact SplitDouble(double v) {
  if (v == 0) return {0, 0};
  int e;
  const double f = std::frexp(v, &e);
  return {int64_t(std::ldexp(f, 53)), e - 53};
}
int BitLengthU64(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }
std::vector<uint8_t> EncodeMf16aKx(const double* x, size_t rows, size_t cols,
                                   bool automatic, int kx_given) {
  if (cols % 32)
    throw std::invalid_argument("EncodeMf16a: MF16-A needs cols % 32 == 0");
  const size_t n = Product(rows, cols, "EncodeMf16a");
  CheckFinite(x, n, "EncodeMf16a");
  const size_t nblk = cols / 32, st = Align16(cols * 2), sst = Align16(nblk);
  int kx = kx_given;
  if (automatic) {  // the smallest nonzero block at the byte 0: amax <= 8 Kmax
                    // 2^(kx - 16)
    double qmin = 0;
    for (size_t i = 0; i < rows * nblk; ++i) {
      double am = 0;
      for (size_t k = 0; k < 32; ++k)
        am = std::max(am, std::fabs(x[i * 32 + k]));
      const double q = am * 65536.0 / double(kMf16Kmax);
      if (am > 0 && (qmin == 0 || q < qmin)) qmin = q;
    }
    kx = qmin > 0 ? CeilLog2(qmin / 8.0) : 0;
  }
  std::vector<uint8_t> d = ActHeader(rows, cols, 16, kx, "EncodeMf16a");
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      const double* v = x + i * cols + 32 * j;
      Exact p[32];
      int emin = INT32_MAX, top = INT32_MIN;  // E of an element: ex + 13 - kx
      for (size_t k = 0; k < 32; ++k) {
        p[k] = SplitDouble(v[k]);
        if (p[k].mant == 0) continue;
        const int ek = p[k].e + 13 - kx;
        emin = std::min(emin, ek);
        top = std::max(top, ek + BitLengthU64(uint64_t(std::llabs(p[k].mant))));
      }
      uint8_t* codes = d.data() + 16 + i * st + 64 * j;
      uint8_t* scale = d.data() + 16 + st * rows + i * sst + j;
      if (top == INT32_MIN) {
        *scale = 0;
        continue;
      }  // an all-zero block: byte 0, codes 0
      const int Eb =
          std::max(emin, top - 70);  // common exponent: num < 2^70; what lies
                                     // below is far under half a node
      i128 num[32];
      uint32_t c = 0;
      for (size_t k = 0; k < 32; ++k) {
        const int sh = p[k].e + 13 - kx - Eb;
        const uint64_t a = uint64_t(std::llabs(p[k].mant));
        const u128 m =
            sh >= 0 ? u128(a) << sh : (-sh >= 64 ? u128(0) : u128(a >> -sh));
        num[k] = p[k].mant < 0 ? -i128(m) : i128(m);
        c = std::max(c, Mf16aNeed(m, Eb + 3));
      }
      *scale = uint8_t(c);
      for (size_t k = 0; k < 32; ++k) {
        const uint16_t code = Mf16aCode(num[k], Eb, c);
        std::memcpy(codes + 2 * k, &code, 2);
      }
    }
  return d;
}
}  // namespace
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols) {
  return EncodeMf16aKx(x, rows, cols, true, 0);
}
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols,
                                 int kx) {
  return EncodeMf16aKx(x, rows, cols, false, kx);
}
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols) {
  return EncodeMf16a(Widen(x, Product(rows, cols, "EncodeMf16a")).data(), rows,
                     cols);
}
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols,
                                 int kx) {
  return EncodeMf16a(Widen(x, Product(rows, cols, "EncodeMf16a")).data(), rows,
                     cols, kx);
}

void DecodeActs(const ActView& x, float* out) {
  const Lut lut = MakeLut(8);
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t k = 0; k < x.cols; ++k) {
      const uint32_t c = x.Code(i, k);
      const int64_t K =
          x.w == 16 ? int64_t(Mf16K(c & 0x7FFFu)) * ((c & 0x8000u) ? -1 : 1)
                    : int64_t(lut.v[c]);
      const int64_t mm = int64_t(Mf8aMm(x.scale[i * x.sstride + k / 32]));
      out[i * x.cols + k] =
          std::ldexp(float(K * mm), x.kx - (x.w == 16 ? 16 : 5));
    }
}
}  // namespace mf
