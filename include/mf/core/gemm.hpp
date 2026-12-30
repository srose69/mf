// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CPU GEMM: D = Q_dst(alpha * A * B^T + beta * C), exact accumulation, one
// rounding Needs mf.hpp, quant.hpp, gemv.hpp. Best with -O3 -march=native
// -fopenmp.
//
//   Tensor D = Gemm(A, B);               // A: M x K, B: N x K, D: M x N
//   Tensor D = Gemm(A, B, opt, &C);      // opt: output format/scale, alpha,
//                                        // beta (mf::Options)
//   GemmFloat(A, B, Source::kFP32, out); // FP32/FP16/BF16 output, one RNE
//                                        // rounding of the exact sum
//
// Integer paths (every Q/U pair, any K): B is decoded once into 16-column
// panels of int16 pairs, A is decoded per block of rows, and a 6x16
// outer-product kernel (vpdpwssd/vpmaddwd) accumulates without horizontal sums.
// Exactness comes from bounds on the lattice integers:
//   - a lane takes 2 products per k-pair, so 2^31 / (2*Ka*Kb) pairs fit an
//   int32 lane before the spill;
//   - block sums d_b (< 2^31) meet the scale product P = Isa*Isb (< 2^32) as
//   d*(Ph*2^24 + Pl),
//     two 32x32->64 products into int64 accumulators that spill to int128 every
//     64 blocks.
// int8 (vpdpbusd, with AVX-VNNI) when both lattices fit int8, int16 otherwise,
// int32 for MF16. Operands the fast paths do not cover (blocks that are not
// multiples of 32, K = 0, no AVX2) go to mf::ref::gemm.
#ifndef MF_CORE_GEMM_HPP_
#define MF_CORE_GEMM_HPP_
#include "mf/core/gemv.hpp"

namespace mf::core {
namespace detail {

// Float outputs from exact sums.
inline unsigned FinalizeFloat(const Tensor& A, const Tensor& B,
                              const std::vector<i128>& dots, Source to,
                              uint32_t* out) {
  const size_t N = B.Rows();
  const int qdot = DotExponent(A, B);
  unsigned flags = 0;
  const size_t cnt = dots.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t idx = 0; idx < cnt; ++idx) {
    const i128 s = dots[idx];
    const bool neg = s < 0 || (!s && FastMinusZero(A, idx / N, B, idx % N));
    const Result r = OutFloat(Mag128(s), neg, qdot, to);
    out[idx] = r.code;
    flags |= r.flags;
  }
  return flags;
}

#if defined(__AVX2__)
inline constexpr size_t
    kMR = 6,
    kNR = 16;  // micro-tile: 6 rows x 16 columns, 12 int32 accumulators
inline constexpr size_t kMC =
    8 * kMR;  // rows per unit: A tile = kMC x KO elements, lives in L2
inline constexpr size_t kNG = 4;  // 16-column panels per unit: 64 columns

// One micro-kernel call covers a segment: a stretch of one block (or of K when
// unblocked) short enough that the int32 lane accumulators cannot overflow.
// Segments never straddle blocks, so a segment has one scale.
struct Seg {
  size_t k0, len, b;
};
inline std::vector<Seg> MakeSegs(size_t K, size_t blen, size_t span) {
  std::vector<Seg> v;
  for (size_t bk = 0, b = 0; bk < K; bk += blen, ++b)
    for (size_t k0 = bk, e = std::min(K, bk + blen); k0 < e; k0 += span)
      v.push_back({k0, std::min(span, e - k0), b});
  return v;
}

// B (N x K) packed into panels of 16 columns: words[p][k/step][col], `step`
// consecutive k per 32-bit word (2 int16 for the int16 path, 4 int8 for the
// int8 path). bsum holds, per segment and column, the sum of b (int8 path:
// removes the +128 bias of A); scales holds the block scale lattice per (panel,
// block, column).
template <bool kI8>
struct PackedB {
  static constexpr size_t kStep = kI8 ? 4 : 2;
  size_t K = 0, N = 0, panels = 0, nb = 0;
  AlignedVector<int32_t> words, bsum, scales;
};
template <bool kI8>
inline PackedB<kI8> PackB(const Tensor& B, const std::vector<Seg>& segs) {
  PackedB<kI8> p;
  p.K = B.Pcols();
  p.N = B.Rows();
  p.panels = (p.N + kNR - 1) / kNR;
  p.nb = B.BlocksPerRow();
  p.words.assign(p.panels * (p.K / p.kStep) * kNR, 0);
  if (kI8) p.bsum.assign(segs.size() * p.panels * kNR, 0);
  if (B.Block()) p.scales.assign(p.panels * p.nb * kNR, 0);
  const QU& sq = Qu(kScaleFormat);
  const size_t N = p.N;
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    AlignedVector<std::conditional_t<kI8, int8_t, int16_t>> row(p.K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (size_t n = 0; n < N; ++n) {
      if constexpr (kI8)
        UnpackI8(B.format(), B.Row(n), p.K, row.data());
      else
        UnpackI16(B.format(), B.Row(n), p.K, row.data());
      const size_t pn = n / kNR, c = n % kNR;
      int32_t* dst = p.words.data() + pn * (p.K / p.kStep) * kNR + c;
      const unsigned char* src =
          reinterpret_cast<const unsigned char*>(row.data());
      for (size_t k = 0; k < p.K / p.kStep; ++k)
        std::memcpy(&dst[k * kNR], src + 4 * k, 4);
      if (kI8)
        for (size_t i = 0; i < segs.size(); ++i) {
          int32_t sum = 0;
          for (size_t k = segs[i].k0; k < segs[i].k0 + segs[i].len; ++k)
            sum += row[k];
          p.bsum[(i * p.panels + pn) * kNR + c] = sum;
        }
      for (size_t b = 0; b < p.nb && B.Block(); ++b)
        p.scales[(pn * p.nb + b) * kNR + c] = QuDec(sq, B.Bscale(n, b));
    }
  }
  return p;
}

// 6 x 16 outer-product kernel over `len` elements of A (row pointers a[r],
// biased u8 on the int8 path).
template <bool kI8>
inline void Ukernel(const void* const* a, const int32_t* bp, size_t len,
                    __m256i (&acc)[kMR][2]) {
  constexpr size_t kStep = PackedB<kI8>::kStep;
  for (size_t k = 0; k < len / kStep; ++k) {
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + k * kNR));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + k * kNR + 8));
#pragma GCC unroll 6
    for (size_t r = 0; r < kMR; ++r) {
      int32_t w;
      std::memcpy(&w, static_cast<const char*>(a[r]) + 4 * k, 4);
      const __m256i av = _mm256_set1_epi32(w);
      if constexpr (kI8) {
#if defined(__AVXVNNI__)
        acc[r][0] = _mm256_dpbusd_avx_epi32(acc[r][0], av, b0);
        acc[r][1] = _mm256_dpbusd_avx_epi32(acc[r][1], av, b1);
#else
        static_assert(!kI8, "the int8 kernel needs AVX-VNNI (-mavxvnni)");
#endif
      } else {
        acc[r][0] = Dp(acc[r][0], av, b0);
        acc[r][1] = Dp(acc[r][1], av, b1);
      }
    }
  }
}

// Exact partial sums of one micro-tile. Unblocked: int64 totals. Blocked: hi/lo
// int64 sums that spill to int128.
struct alignas(32) Tile {
  int64_t t64[kMR][kNR];
  int64_t lo[kMR][2][2][4], hi[kMR][2][2][4];  // [row][vec][even/odd][lane]
  i128 tot[kMR][kNR];
  int since_spill;
  void Clear() { std::memset(static_cast<void*>(this), 0, sizeof(*this)); }
  void Spill() {
    for (size_t r = 0; r < kMR; ++r)
      for (size_t v = 0; v < 2; ++v)
        for (size_t eo = 0; eo < 2; ++eo)
          for (size_t i = 0; i < 4; ++i) {
            tot[r][8 * v + 2 * i + eo] +=
                i128(u128(i128(hi[r][v][eo][i])) << 24) + lo[r][v][eo][i];
            lo[r][v][eo][i] = 0;
            hi[r][v][eo][i] = 0;
          }
    since_spill = 0;
  }
};
inline void FlushPlain(Tile& t, const __m256i (&acc)[kMR][2]) {
  for (size_t r = 0; r < kMR; ++r)
    for (size_t v = 0; v < 2; ++v) {
      __m256i* d = reinterpret_cast<__m256i*>(&t.t64[r][8 * v]);
      _mm256_store_si256(
          d, _mm256_add_epi64(
                 _mm256_load_si256(d),
                 _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc[r][v]))));
      _mm256_store_si256(
          d + 1, _mm256_add_epi64(_mm256_load_si256(d + 1),
                                  _mm256_cvtepi32_epi64(
                                      _mm256_extracti128_si256(acc[r][v], 1))));
    }
}
// acc holds block sums d (int32 lanes); multiply by P = Isa*Isb exactly: d*Pl
// and d*Ph, |P| = Ph*2^24 + Pl. The signs of the two scales go onto d
// (vpsignd), so signed block scales cost two instructions.
inline void FlushScaled(Tile& t, const __m256i (&acc)[kMR][2],
                        const int32_t (&isa)[kMR], const int32_t* isb16) {
  const __m256i mask = _mm256_set1_epi64x(0xFFFFFF);
  __m256i bsg[2], be[2], bo[2];
  for (size_t v = 0; v < 2; ++v) {
    bsg[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(isb16 + 8 * v));
    const __m256i ab = _mm256_abs_epi32(bsg[v]);
    be[v] = ab;
    bo[v] = _mm256_srli_epi64(ab, 32);
  }
  for (size_t r = 0; r < kMR; ++r) {
    const __m256i ia = _mm256_set1_epi32(isa[r]),
                  iaa = _mm256_set1_epi32(isa[r] < 0 ? -isa[r] : isa[r]);
    for (size_t v = 0; v < 2; ++v) {
      const __m256i pe = _mm256_mul_epi32(iaa, be[v]),
                    po = _mm256_mul_epi32(iaa, bo[v]);
      const __m256i d =
          _mm256_sign_epi32(_mm256_sign_epi32(acc[r][v], ia), bsg[v]);
      auto upd = [&](size_t eo, __m256i dd, __m256i pp) {
        __m256i* lo = reinterpret_cast<__m256i*>(t.lo[r][v][eo]);
        __m256i* hi = reinterpret_cast<__m256i*>(t.hi[r][v][eo]);
        _mm256_store_si256(
            lo,
            _mm256_add_epi64(_mm256_load_si256(lo),
                             _mm256_mul_epi32(dd, _mm256_and_si256(pp, mask))));
        _mm256_store_si256(
            hi,
            _mm256_add_epi64(_mm256_load_si256(hi),
                             _mm256_mul_epi32(dd, _mm256_srli_epi64(pp, 24))));
      };
      upd(0, d, pe);
      upd(1, _mm256_srli_epi64(d, 32), po);
    }
  }
}

// Exact dots of all A rows with all B rows on the integer lattices (int16
// pairs, or int8 quads with vpdpbusd). Work units are (K slice) x (64-column
// group) x (48-row block), dynamically scheduled over all cores:
//   - the A block (48 x KO) is decoded once per unit into a thread-local tile
//   that stays in L2;
//   - for a panel, B is read in segments (<= 8 KB) that sit in L1 while all 8
//   micro-tiles of the block use it;
//   - tile state (exact int64 / int128 partial sums) stays in a small
//   per-thread array across K chunks;
//   - skinny problems split K: integer sums are exact, so the slices merge
//   bit-exactly.
template <bool kI8>
inline void DotsTiled(const Tensor& A, const Tensor& B, i128* dots) {
  using AT = std::conditional_t<kI8, uint8_t, int16_t>;
  constexpr size_t kStep = PackedB<kI8>::kStep;
  const size_t M = A.Rows(), N = B.Rows(), K = A.Pcols(), nb = A.BlocksPerRow();
  const int64_t prod =
      int64_t(Qu(A.format()).kmax + (kI8 ? 128 : 0)) * Qu(B.format()).kmax;
  const size_t lim =
      size_t(std::max<int64_t>(1, INT32_MAX / (int64_t(kStep) * prod))) *
      kStep;  // elements per lane bound
  const bool blk = A.Block() != 0;
  const size_t blen = blk ? size_t(A.Block()) : K;
  const size_t span = std::max<size_t>(8, std::min(blen, lim) / 8 * 8);
  const std::vector<Seg> segs = MakeSegs(K, blen, span);
  const PackedB<kI8> pb = PackB<kI8>(B, segs);
  const QU& sq = Qu(kScaleFormat);
  const size_t KO = kI8 ? 2048 : 1024;  // elements per A chunk
  std::vector<size_t> chunk = {0};      // segment index where each chunk starts
  for (size_t i = 0, acc = 0; i < segs.size(); ++i) {
    if (acc >= KO) {
      chunk.push_back(i);
      acc = 0;
    }
    acc += segs[i].len;
  }
  chunk.push_back(segs.size());
  const size_t nch = chunk.size() - 1;
  const size_t mbn = (M + kMC - 1) / kMC, ngn = (pb.panels + kNG - 1) / kNG,
               units = mbn * ngn;
  const size_t S = KSlices(units, nch);
  std::vector<i128> part(S > 1 ? S * M * N : 0);
  size_t kc_max = 0;
  for (size_t c = 0; c < nch; ++c) {
    const Seg &f = segs[chunk[c]], &l = segs[chunk[c + 1] - 1];
    kc_max = std::max(kc_max, l.k0 + l.len - f.k0);
  }
  const size_t total = units * S;
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    AlignedVector<AT> atile(kMC * kc_max);
    AlignedVector<AT> zero(kc_max, kI8 ? AT(0x80) : AT(0));
    std::vector<Tile, AlignedAlloc<Tile, 64>> tiles(kNG * (kMC / kMR));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (size_t u = 0; u < total; ++u) {
      const size_t s = u / units, rem = u % units, g = rem / mbn,
                   mb = rem % mbn;
      const size_t m0 = mb * kMC, rows = std::min(kMC, M - m0),
                   mts = (rows + kMR - 1) / kMR;
      const size_t p0 = g * kNG, p1 = std::min(pb.panels, p0 + kNG);
      i128* out = S > 1 ? part.data() + s * M * N : dots;
      for (size_t i = 0; i < (p1 - p0) * mts; ++i) tiles[i].Clear();
      for (size_t c = nch * s / S; c < nch * (s + 1) / S; ++c) {
        const size_t sb = chunk[c], se = chunk[c + 1], kb = segs[sb].k0,
                     kc = segs[se - 1].k0 + segs[se - 1].len - kb;
        for (size_t r = 0; r < rows; ++r) {
          AT* d = atile.data() + r * kc;
          if constexpr (kI8) {
            UnpackI8(A.format(), A.Row(m0 + r) + kb * size_t(A.Width()) / 8, kc,
                     reinterpret_cast<int8_t*>(d));
            for (size_t k = 0; k < kc; ++k)
              d[k] ^= 0x80;  // int8 -> u8, bias 128
          } else
            UnpackI16(A.format(), A.Row(m0 + r) + kb * size_t(A.Width()) / 8,
                      kc, d);
        }
        for (size_t p = p0; p < p1; ++p) {
          const int32_t* bp = pb.words.data() + p * (K / kStep) * kNR;
          for (size_t i = sb; i < se; ++i) {
            const Seg& sg = segs[i];
            for (size_t mt = 0; mt < mts; ++mt) {
              const void* a[kMR];
              int32_t isa[kMR];
              for (size_t r = 0; r < kMR; ++r) {
                const size_t row = mt * kMR + r;
                a[r] = row < rows ? atile.data() + row * kc + (sg.k0 - kb)
                                  : zero.data();
              }
              __m256i acc[kMR][2];
              for (auto& r : acc) r[0] = r[1] = _mm256_setzero_si256();
              Ukernel<kI8>(a, bp + (sg.k0 / kStep) * kNR, sg.len, acc);
              Tile& t = tiles[(p - p0) * mts + mt];
              if (kI8)
                for (size_t v = 0; v < 2; ++v) {
                  const __m256i corr = _mm256_slli_epi32(
                      _mm256_load_si256(reinterpret_cast<const __m256i*>(
                          pb.bsum.data() + (i * pb.panels + p) * kNR + 8 * v)),
                      7);
                  for (auto& r : acc) r[v] = _mm256_sub_epi32(r[v], corr);
                }
              if (blk) {
                for (size_t r = 0; r < kMR; ++r) {
                  const size_t row = m0 + mt * kMR + r;
                  isa[r] =
                      mt * kMR + r < rows ? QuDec(sq, A.Bscale(row, sg.b)) : 0;
                }
                FlushScaled(t, acc, isa,
                            pb.scales.data() + (p * nb + sg.b) * kNR);
                if (++t.since_spill == 64) t.Spill();
              } else
                FlushPlain(t, acc);
            }
          }
        }
      }
      for (size_t p = p0; p < p1; ++p)
        for (size_t mt = 0; mt < mts; ++mt) {
          Tile& t = tiles[(p - p0) * mts + mt];
          if (blk) t.Spill();
          for (size_t r = 0; r < kMR && mt * kMR + r < rows; ++r)
            for (size_t c = 0; c < kNR && p * kNR + c < N; ++c)
              out[(m0 + mt * kMR + r) * N + p * kNR + c] =
                  blk ? t.tot[r][c] : i128(t.t64[r][c]);
        }
    }
  }
  if (S > 1) {
    const size_t cnt = M * N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < cnt; ++i) {
      i128 a = 0;
      for (size_t s = 0; s < S; ++s) a += part[s * M * N + i];
      dots[i] = a;
    }
  }
}
#endif

// Wide path (some operand is MF16): int32 lattices, int64 sums in runs of 2^15
// elements.
inline void DotsWide(const Tensor& A, const Tensor& B, i128* dots) {
  const size_t M = A.Rows(), N = B.Rows(), K = A.Pcols();
  const QU& sq = Qu(kScaleFormat);
  std::vector<int32_t> bw(N * K);
  for (size_t n = 0; n < N; ++n) DecodeRowI32(B, n, bw.data() + n * K);
  const size_t blk = A.Block() ? size_t(A.Block()) : K;
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<int32_t> row(K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (size_t r = 0; r < M; ++r) {
      DecodeRowI32(A, r, row.data());
      for (size_t n = 0; n < N; ++n) {
        i128 acc = 0;
        for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
          const i128 d =
              DotI32(row.data() + k0, bw.data() + n * K + k0, blk, 32768);
          // the product of two MF16 block scales: |.| <= 48126^2 < 2^32, exact
          // in int64
          acc += A.Block() ? d * i128(int64_t(QuDec(sq, A.Bscale(r, b))) *
                                      QuDec(sq, B.Bscale(n, b)))
                           : d;
        }
        dots[r * N + n] = acc;
      }
    }
  }
}
// The decode-once kernel wins for up to 8 vectors without blocks and up to 4
// with blocks (measured: beyond that it ties or loses to the tiled GEMM; with
// blocks the per-vector scale application dominates).
inline size_t MultiMax(const Tensor& A) { return A.Block() ? 4 : 8; }

// The integer kernel an operand pair runs on.
enum class Path : uint8_t { kInt8, kInt16, kInt32, kReference };
inline Path SelectPath(const Tensor& A, const Tensor& B) {
  if (!FastOk(A, B)) return Path::kReference;
  if (IsWide(A.format()) || IsWide(B.format())) return Path::kInt32;
#if defined(__AVXVNNI__)
  if (IsI8(A.format()) && IsI8(B.format())) return Path::kInt8;
#endif
#if defined(__AVX2__)
  return Path::kInt16;
#else
  return Path::kReference;
#endif
}
inline const char* PathName(Path p) {
  static const char* n[] = {"int8", "int16", "int32", "reference"};
  return n[int(p)];
}
// Exact sums on the integer paths. Returns false when the operands need the
// reference path (see SelectPath).
inline bool ComputeDots(const Tensor& A, const Tensor& B,
                        std::vector<i128>& dots) {
  const Path p = SelectPath(A, B);
  if (p == Path::kReference) return false;
  const Tensor &a = A, &b = B;
  dots.assign(A.Rows() * B.Rows(), 0);
  if (b.Rows() == 1) {
    GemvDots(a, b, dots.data());
    return true;
  }
#if defined(__AVX2__)
  if (b.Rows() <= MultiMax(a) &&
      p !=
          Path::kInt32) {  // batch decode: decode each row once for all vectors
#if defined(__AVXVNNI__)
    if (p == Path::kInt8) {
      DotsMulti<true>(a, b, dots.data());
      return true;
    }
#endif
    DotsMulti<false>(a, b, dots.data());
    return true;
  }
#endif
  switch (p) {
#if defined(__AVXVNNI__)
    case Path::kInt8:
      DotsTiled<true>(a, b, dots.data());
      return true;
#endif
#if defined(__AVX2__)
    case Path::kInt16:
      DotsTiled<false>(a, b, dots.data());
      return true;
#endif
    default:
      DotsWide(a, b, dots.data());
      return true;
  }
}
}  // namespace detail

inline Tensor Gemm(const Tensor& A, const Tensor& B, const Options& opt = {},
                   const Tensor* C = nullptr) {
  ref::CheckGemm(A, B, C);
  std::vector<i128> dots;
  if (opt.kernel == Kernel::kReference || !detail::ComputeDots(A, B, dots))
    return ref::Gemm(A, B, opt, C);
  return detail::Finalize(A, B, dots, opt, C);
}
// FP output (alpha = 1, no C): the exact sum rounded once (RNE) into
// FP16/BF16/FP32 bits.
// The exact sums of A B^T (alpha = 1, no C) for an output that is rounded
// elsewhere: sums[m * B.Rows() + n], the value of a sum being the integer times
// 2^q. Returns q.
inline int GemmSums(const Tensor& A, const Tensor& B, std::vector<i128>& sums) {
  ref::CheckGemm(A, B, nullptr);
  if (!detail::ComputeDots(A, B, sums)) {
    const ref::Mat a(A), b(B);
    sums.assign(A.Rows() * B.Rows(), 0);
    for (size_t i = 0; i < A.Rows(); ++i)
      for (size_t j = 0; j < B.Rows(); ++j)
        sums[i * B.Rows() + j] = ref::DotProduct(a, i, b, j).sum;
  }
  return detail::DotExponent(A, B);
}
inline unsigned GemmFloat(const Tensor& A, const Tensor& B, Source to,
                          uint32_t* out) {
  ref::CheckGemm(A, B, nullptr);
  std::vector<i128> dots;
  if (!detail::ComputeDots(A, B, dots)) return ref::GemmFloat(A, B, to, out);
  return detail::FinalizeFloat(A, B, dots, to, out);
}
inline unsigned GemmF32(const Tensor& A, const Tensor& B, float* out) {
  static_assert(sizeof(float) == 4, "float must be binary32");
  std::vector<uint32_t> words(A.Rows() * B.Rows());
  const unsigned flags = GemmFloat(A, B, Source::kFP32, words.data());
  std::memcpy(out, words.data(), words.size() * sizeof(float));
  return flags;
}
}  // namespace mf::core
#endif  // MF_CORE_GEMM_HPP_
