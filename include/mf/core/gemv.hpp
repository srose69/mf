// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CPU GEMV: y = Q_dst(alpha * A * x + beta * c), exact accumulation, one
// rounding Needs mf.hpp, quant.hpp. Best with -O3 -march=native -fopenmp (AVX2,
// AVX-VNNI, OpenMP).
//
//   Tensor y = gemv(A, x);            // A: M x K, x: 1 x K (or K x 1 without
//   blocks), y: M x 1 Tensor y = gemv(A, x, opt, &c);   // opt: output format
//   and scale, alpha, beta (as in mf::Options)
//
// Integer path: every Q/U pair, any K (tails are zero-padded), blocks of
// 32/64/128/..., signed block scales. Narrow formats (MF4/6/8, |I| <= 1184):
// int16 lattices with vpmaddwd/vpdpwssd; MF16: int32 with int64 sums. Blocks
// that are not multiples of 32, K = 0 and CPUs without AVX2 go to
// mf::ref::gemm.
#ifndef MF_CORE_GEMV_HPP_
#define MF_CORE_GEMV_HPP_
#include "mf/core/quant.hpp"

namespace mf::core {
namespace detail {

// ----------------------------------------------------------------
// applicability check and shared tail Integer path applies to every Q/U pair
// with K > 0 and block a multiple of 32 (or no blocks). K tails need no code:
// tensors are stored padded to pcols() with zero codes (lattice 0).
inline bool FastOk(const Tensor& A, const Tensor& B) {
  if (A.Cols() == 0 || A.Block() != B.Block()) return false;
  return !A.Block() || A.Block() % 32 == 0;
}
inline bool IsWide(Format f) { return Qu(f).kmax > 32767; }
// Exponent of the dot: value = acc * 2^qdot.
inline int DotExponent(const Tensor& A, const Tensor& B) {
  const int q =
      A.Scale() - LatticeH(A.format()) + B.Scale() - LatticeH(B.format());
  return A.Block() ? q - 2 * kScaleH : q;
}
// -0 if every product is zero and negative (sign rule of zero sums); called
// only when the exact sum is 0.
inline bool FastMinusZero(const Tensor& A, size_t i, const Tensor& B,
                          size_t j) {
  const QU &qa = Qu(A.format()), &qb = Qu(B.format()), &sq = Qu(kScaleFormat);
  const size_t K = A.Cols();
  if (!K) return false;
  for (size_t k = 0; k < K; ++k) {
    const uint32_t a = A.Get(i * K + k), b = B.Get(j * K + k);
    if (QuMag(qa, a) && QuMag(qb, b)) return false;
    bool s = ((a & qa.sign) != 0) ^ ((b & qb.sign) != 0);
    if (A.Block()) {
      const size_t blk = size_t(A.Block());
      s ^= ((A.Bscale(i, k / blk) & sq.sign) != 0) ^
           ((B.Bscale(j, k / blk) & sq.sign) != 0);
    }
    if (!s) return false;
  }
  return true;
}
// Exact sums dots[M*N] -> output tensor (alpha, beta, C, formats, flags as in
// ref::Gemm).
inline Tensor Finalize(const Tensor& A, const Tensor& B,
                       const std::vector<i128>& dots, const Options& opt,
                       const Tensor* C) {
  const size_t M = A.Rows(), N = B.Rows(), K = A.Cols();
  const Format f = opt.out == Format::kSame ? A.format() : opt.out;
  Tensor y(M, N, f, opt.scale);
  if (!y.Size()) return y;
  const int qdot = DotExponent(A, B);
  const bool used = opt.alpha.M() != 0 && K != 0;
  std::vector<uint32_t> codes(y.Size());
  unsigned flags = 0;
  const size_t cnt = y.Size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t idx = 0; idx < cnt; ++idx) {
    Dot d;
    if (used) {
      d.sum = dots[idx];
      d.neg = d.sum < 0 || (!d.sum && FastMinusZero(A, idx / N, B, idx % N));
    }
    const Result r = Finish(d, qdot, opt, f, C, idx, used);
    codes[idx] = r.code;
    flags |= r.flags;
  }
  ForRowChunks(y, [&](size_t r, size_t c0, size_t len) {
    PackRun(y.Row(r) + c0 * size_t(y.Width()) / 8, y.Width(), len,
            [&](size_t i) { return codes[r * N + c0 + i]; });
  });
  y.flags = flags;
  return y;
}

// ---------------------------------------------------------------- dot products
// on integer lattices Flush limit: groups of 32 elements whose TOTAL (all
// lanes) is still safe in int32, so the lanes can be reduced in int32 with hadd
// and only the result widens: 32 * Ka * Kb * groups < 2^31.
inline int GroupLimit(Format a, Format b) {
  const int64_t p = int64_t(Qu(a).kmax) * Qu(b).kmax * 32;
  return int(std::max<int64_t>(1, INT32_MAX / p));
}
// Slices along K for skinny problems (tasks: the work items without a split;
// k_pieces: the pieces K can be cut into): integer sums are exact, so partial
// sums merge bit-exactly.
inline size_t KSlices(size_t tasks, size_t k_pieces) {
  const size_t want = size_t(ThreadCount()) * 6;
  if (tasks >= want || k_pieces < 2) return 1;
  return std::min(k_pieces, (want + tasks - 1) / tasks);
}

#if defined(__AVX2__)
inline __m256i Dp(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
  return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
  return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}
// int8 lattices (kmax <= 127): |a| as u8 and sign(a)*x as s8, so one vpdpbusd
// does 32 products.
inline __m256i Dp8(__m256i acc, __m256i a, __m256i x) {
  const __m256i ua = _mm256_sign_epi8(a, a), sx = _mm256_sign_epi8(x, a);
#if defined(__AVXVNNI__)
  return _mm256_dpbusd_avx_epi32(acc, ua, sx);
#else
  return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ua, sx),
                                                 _mm256_set1_epi16(1)));
#endif
}
inline int32_t Hsum1(
    __m256i v) {  // eight int32 -> one int32 (caller guarantees the total fits)
  __m128i t =
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  t = _mm_hadd_epi32(t, t);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(t, t));
}
// Four rows at once: three hadd's turn four accumulators into four totals, no
// per-row shuffles.
inline __m128i Hsum4(__m256i a, __m256i b, __m256i c, __m256i d) {
  const __m256i h =
      _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
  return _mm_add_epi32(_mm256_castsi256_si128(h),
                       _mm256_extracti128_si256(h, 1));
}
template <size_t kR>
inline void FlushRows(__m256i (&v)[kR], int64_t (&d)[kR]) {
  if constexpr (kR == 4) {
    alignas(16) int32_t t[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(t),
                    Hsum4(v[0], v[1], v[2], v[3]));
    for (size_t r = 0; r < 4; ++r) d[r] += t[r];
  } else {
    for (size_t r = 0; r < kR; ++r) d[r] += Hsum1(v[r]);
  }
  for (size_t r = 0; r < kR; ++r) v[r] = _mm256_setzero_si256();
}
// R weight rows against one vector over groups [gbeg, gend). Lane = int16 pairs
// (Lane16) or int8 quads. Blk: per-block sums times the scale product Isa*Isx
// (block b starts at group b*gpb).
template <int kW, size_t kR, bool kBlk, bool kI8>
inline void RowsDot(const simd::Ctx& c, const uint8_t* const* rp,
                    const uint16_t* const* bp, const void* xv,
                    const int64_t* isx, size_t gbeg, size_t gend, size_t gpb,
                    int gmax, const QU& sq, i128* out) {
  const size_t nblk = (gend - gbeg) / gpb;
  i128 acc[kR];
  for (size_t r = 0; r < kR; ++r) acc[r] = 0;
  for (size_t b = 0; b < nblk; ++b) {
    __m256i v[kR];
    int64_t d[kR];
    for (size_t r = 0; r < kR; ++r) {
      v[r] = _mm256_setzero_si256();
      d[r] = 0;
    }
    int cnt = 0;
    const size_t g0 = gbeg + b * gpb;
    for (size_t g = g0; g < g0 + gpb; ++g) {
      if constexpr (kI8) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            static_cast<const int8_t*>(xv) + g * 32));
        for (size_t r = 0; r < kR; ++r)
          v[r] = Dp8(v[r], simd::Load32i8<kW>(c, rp[r] + g * 4 * kW), x);
      } else {
        const int16_t* xi = static_cast<const int16_t*>(xv);
        const __m256i x0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi + g * 32));
        const __m256i x1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xi + g * 32 + 16));
        for (size_t r = 0; r < kR; ++r) {
          __m256i a0, a1;
          simd::Load32<kW>(c, rp[r] + g * 4 * kW, a0, a1);
          v[r] = Dp(Dp(v[r], a0, x0), a1, x1);
        }
      }
      if (++cnt == gmax) {
        FlushRows<kR>(v, d);
        cnt = 0;
      }
    }
    FlushRows<kR>(v, d);
    for (size_t r = 0; r < kR; ++r) {
      // the product of the two block scales (MF16 lattice integers): |.| <=
      // 48126^2 < 2^32, exact in int64
      if (kBlk)
        acc[r] += i128(d[r]) *
                  i128(int64_t(QuDec(sq, bp[r][g0 / gpb])) * isx[g0 / gpb]);
      else
        acc[r] += d[r];
    }
  }
  for (size_t r = 0; r < kR; ++r) out[r] = acc[r];
}
// All rows of A against x, split into (row quad) x (K slice) tasks scheduled
// dynamically (P/E cores differ).
template <int kW, bool kI8>
inline void DotsNarrowW(const Tensor& A, const void* xv,
                        const std::vector<int64_t>& isx, int gmax, i128* out) {
  const size_t M = A.Rows(), K = A.Pcols(), groups = K / 32,
               rowb = A.RowBytes();
  const bool blk = A.Block() != 0;
  const size_t gpb = blk ? size_t(A.Block()) / 32 : groups;
  const simd::Ctx c = simd::MakeCtx(A.format());
  const QU& sq = Qu(kScaleFormat);
  const size_t nq = (M + 3) / 4, unit = blk ? gpb : 64,
               units = (groups + unit - 1) / unit;
  const size_t S = KSlices(nq, units);
  std::vector<i128> part(S > 1 ? S * M : 0);
  const size_t tasks = nq * S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (size_t t = 0; t < tasks; ++t) {
    const size_t s = t / nq, q = t % nq, r0 = q * 4,
                 rows = std::min<size_t>(4, M - r0);
    const size_t gb = s * units / S * unit,
                 ge = std::min(groups, (s + 1) * units / S * unit);
    i128* dst = S > 1 ? part.data() + s * M + r0 : out + r0;
    auto run = [&](size_t r, auto rt) {
      constexpr size_t kR = decltype(rt)::value;
      const uint8_t* rp[kR];
      const uint16_t* bp[kR];
      for (size_t i = 0; i < kR; ++i) {
        rp[i] = A.Data() + (r + i) * rowb;
        bp[i] = blk ? A.BlockScalesRow(r + i) : nullptr;
      }
      const size_t g_per = blk ? gpb : ge - gb;
      if (blk)
        RowsDot<kW, kR, true, kI8>(c, rp, bp, xv, isx.data(), gb, ge, g_per,
                                   gmax, sq, dst + (r - r0));
      else
        RowsDot<kW, kR, false, kI8>(c, rp, bp, xv, isx.data(), gb, ge, g_per,
                                    gmax, sq, dst + (r - r0));
    };
    if (rows == 4)
      run(r0, std::integral_constant<size_t, 4>{});
    else
      for (size_t i = 0; i < rows; ++i)
        run(r0 + i, std::integral_constant<size_t, 1>{});
  }
  if (S > 1) {
    for (size_t r = 0; r < M; ++r) {
      i128 a = 0;
      for (size_t s = 0; s < S; ++s) a += part[s * M + r];
      out[r] = a;
    }
  }
}
#endif

#if defined(__AVX2__)
// Small N (batch decode, 2..16 vectors): one row is decoded ONCE per group of
// 32 weights and dotted with NV activation vectors held in registers/L1 as
// xg[g][nv][32]; no int16 tile is ever written. NV in {1,2,4,8}. Reduction:
// hsum4 over four vectors at a time (the accumulators of different vectors are
// the four inputs).
template <size_t kNv>
inline void FlushVecs(__m256i (&v)[kNv], int64_t (&d)[kNv]) {
  for (size_t n = 0; n < kNv; n += 4) {
    if constexpr (kNv >= 4) {
      alignas(16) int32_t t[4];
      _mm_store_si128(reinterpret_cast<__m128i*>(t),
                      Hsum4(v[n], v[n + 1], v[n + 2], v[n + 3]));
      for (size_t i = 0; i < 4; ++i) d[n + i] += t[i];
    } else {
      for (size_t i = 0; i < kNv; ++i) d[i] += Hsum1(v[i]);
    }
  }
  for (size_t n = 0; n < kNv; ++n) v[n] = _mm256_setzero_si256();
}
template <int kW, size_t kNv, bool kBlk, bool kI8>
inline void MultiRow(const simd::Ctx& c, const uint8_t* rp, const uint16_t* bp,
                     const void* xg, const int64_t* isx, size_t nb, size_t gbeg,
                     size_t gend, size_t gpb, int gmax, const QU& sq,
                     i128* out) {
  const size_t nblk = (gend - gbeg) / gpb;
  i128 acc[kNv];
  for (size_t n = 0; n < kNv; ++n) acc[n] = 0;
  for (size_t b = 0; b < nblk; ++b) {
    __m256i v[kNv];
    int64_t d[kNv];
    for (size_t n = 0; n < kNv; ++n) {
      v[n] = _mm256_setzero_si256();
      d[n] = 0;
    }
    int cnt = 0;
    const size_t g0 = gbeg + b * gpb;
    for (size_t g = g0; g < g0 + gpb; ++g) {
      if constexpr (kI8) {
        const __m256i a = simd::Load32i8<kW>(c, rp + g * 4 * kW),
                      ua = _mm256_sign_epi8(a, a);
        const int8_t* x = static_cast<const int8_t*>(xg) + g * kNv * 32;
        for (size_t n = 0; n < kNv; ++n) {
          const __m256i sx = _mm256_sign_epi8(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + n * 32)),
              a);
#if defined(__AVXVNNI__)
          v[n] = _mm256_dpbusd_avx_epi32(v[n], ua, sx);
#else
          v[n] = _mm256_add_epi32(
              v[n], _mm256_madd_epi16(_mm256_maddubs_epi16(ua, sx),
                                      _mm256_set1_epi16(1)));
#endif
        }
      } else {
        __m256i a0, a1;
        simd::Load32<kW>(c, rp + g * 4 * kW, a0, a1);
        const int16_t* x = static_cast<const int16_t*>(xg) + g * kNv * 32;
        for (size_t n = 0; n < kNv; ++n)
          v[n] = Dp(Dp(v[n], a0,
                       _mm256_loadu_si256(
                           reinterpret_cast<const __m256i*>(x + n * 32))),
                    a1,
                    _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(x + n * 32 + 16)));
      }
      if (++cnt == gmax) {
        FlushVecs<kNv>(v, d);
        cnt = 0;
      }
    }
    FlushVecs<kNv>(v, d);
    if (kBlk) {
      const int64_t ia = QuDec(sq, bp[g0 / gpb]);
      // the product of the two block scales (MF16 lattice integers): |.| <=
      // 48126^2 < 2^32, exact in int64
      for (size_t n = 0; n < kNv; ++n)
        acc[n] += i128(d[n]) * i128(ia * isx[n * nb + g0 / gpb]);
    } else {
      for (size_t n = 0; n < kNv; ++n) acc[n] += d[n];
    }
  }
  for (size_t n = 0; n < kNv; ++n) out[n] = acc[n];
}
// One packed group of NV activation vectors (zero padded): xg[g][nv][32], block
// scales isx[nv][nb].
template <class XT>
struct VecChunk {
  size_t n0 = 0, real = 0, nv = 0;
  std::vector<XT> xg;
  std::vector<int64_t> isx;
};
template <int kW, bool kI8, class XT>
inline void MultiOne(const VecChunk<XT>& ch, const simd::Ctx& c,
                     const uint8_t* rp, const uint16_t* bp, size_t nb,
                     size_t gb, size_t ge, size_t gpb, int gmax, const QU& sq,
                     i128* res) {
  const bool blk = bp != nullptr;
  const void* xg = ch.xg.data();
  const int64_t* isx = ch.isx.data();
  auto run = [&](auto nvc) {
    constexpr size_t kNv = decltype(nvc)::value;
    if (blk)
      MultiRow<kW, kNv, true, kI8>(c, rp, bp, xg, isx, nb, gb, ge, gpb, gmax,
                                   sq, res);
    else
      MultiRow<kW, kNv, false, kI8>(c, rp, bp, xg, isx, nb, gb, ge, gpb, gmax,
                                    sq, res);
  };
  switch (ch.nv) {  // 8, 4, 2 or 1 (DotsMulti)
    case 8:
      run(std::integral_constant<size_t, 8>{});
      break;
    case 4:
      run(std::integral_constant<size_t, 4>{});
      break;
    case 2:
      run(std::integral_constant<size_t, 2>{});
      break;
    default:
      run(std::integral_constant<size_t, 1>{});
  }
}
// dots[m * N + n] for 2 <= N <= 16 on the integer lattices (int16, or int8 when
// both fit).
template <bool kI8>
inline void DotsMulti(const Tensor& A, const Tensor& B, i128* dots) {
  using XT = std::conditional_t<kI8, int8_t, int16_t>;
  const size_t M = A.Rows(), N = B.Rows(), K = A.Pcols(), groups = K / 32,
               rowb = A.RowBytes(), nb = A.BlocksPerRow();
  const bool blk = A.Block() != 0;
  const size_t gpb = blk ? size_t(A.Block()) / 32 : groups;
  const simd::Ctx c = simd::MakeCtx(A.format());
  const QU& sq = Qu(kScaleFormat);
  const int gmax = GroupLimit(A.format(), B.format());
  // vector chunks: 8, then the smallest NV in {1,2,4,8} covering the rest
  // (padding vectors are zero)
  std::vector<VecChunk<XT>> chunks;
  std::vector<XT> row(K);
  for (size_t n0 = 0; n0 < N;) {
    const size_t left = N - n0;
    const size_t nv = left > 4 ? 8 : left > 2 ? 4 : left;
    VecChunk<XT> ch;
    ch.n0 = n0;
    ch.real = std::min(left, nv);
    ch.nv = nv;
    ch.xg.assign(groups * nv * 32, 0);
    if (blk) ch.isx.assign(nv * nb, 0);
    for (size_t n = 0; n < ch.real; ++n) {
      if constexpr (kI8)
        UnpackI8(B.format(), B.Row(n0 + n), K, row.data());
      else
        UnpackI16(B.format(), B.Row(n0 + n), K, row.data());
      for (size_t g = 0; g < groups; ++g)
        std::memcpy(ch.xg.data() + (g * nv + n) * 32, row.data() + g * 32,
                    32 * sizeof(XT));
      for (size_t b = 0; blk && b < nb; ++b)
        ch.isx[n * nb + b] = QuDec(sq, B.Bscale(n0 + n, b));
    }
    n0 += ch.real;
    chunks.push_back(std::move(ch));
  }
  const size_t unit = blk ? gpb : 64, units = (groups + unit - 1) / unit;
  const size_t S = KSlices(M * chunks.size(), units);
  std::vector<i128> part(S > 1 ? S * M * N : 0);
  const size_t tasks = M * chunks.size() * S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
  for (size_t t = 0; t < tasks; ++t) {
    const size_t s = t / (M * chunks.size()), rem = t % (M * chunks.size());
    const VecChunk<XT>& ch = chunks[rem / M];
    const size_t m = rem % M;
    const size_t gb = s * units / S * unit,
                 ge = std::min(groups, (s + 1) * units / S * unit);
    if (ge <= gb) continue;
    i128 res[8];
    const uint8_t* rp = A.Data() + m * rowb;
    const uint16_t* bp = blk ? A.BlockScalesRow(m) : nullptr;
    const size_t g_per = blk ? gpb : ge - gb;
    if (kI8) {
      if (A.Width() == 4)
        MultiOne<4, kI8>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
      else
        MultiOne<6, kI8>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
    } else {
      switch (A.Width()) {
        case 4:
          MultiOne<4, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
          break;
        case 6:
          MultiOne<6, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
          break;
        default:
          MultiOne<8, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
      }
    }
    i128* dst = S > 1 ? part.data() + s * M * N : dots;
    for (size_t n = 0; n < ch.real; ++n) dst[m * N + ch.n0 + n] = res[n];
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

// Portable path for int16 lattices: unpack a row, then reduce it in scalar
// code.
inline void DotsNarrowPortable(const Tensor& A, const std::vector<int16_t>& xi,
                               const std::vector<int64_t>& isx, i128* out) {
  const size_t M = A.Rows(), K = A.Pcols(), rowb = A.RowBytes();
  const size_t blk = A.Block() ? size_t(A.Block()) : K;
  const QU& sq = Qu(kScaleFormat);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
  for (size_t r = 0; r < M; ++r) {
    std::vector<int16_t> row(K);
    UnpackI16(A.format(), A.Data() + r * rowb, K, row.data());
    i128 acc = 0;
    for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
      int64_t d = 0;
      for (size_t k = k0; k < k0 + blk; ++k) d += int64_t(row[k]) * xi[k];
      // the product of the two block scales (MF16 lattice integers): |.| <=
      // 48126^2 < 2^32, exact in int64
      acc += A.Block()
                 ? i128(d) * i128(int64_t(QuDec(sq, A.Bscale(r, b))) * isx[b])
                 : i128(d);
    }
    out[r] = acc;
  }
}

// Wide path (at least one operand is MF16): int32 lattices, int64 sums in runs
// of up to 2^15 elements.
inline void DecodeRowI32(const Tensor& t, size_t row,
                         int32_t* dst) {  // pcols() values
  UnpackI32(t.format(), t.Row(row), t.Pcols(), dst);
}
inline i128 DotI32(const int32_t* a, const int32_t* b, size_t n, size_t chunk) {
  i128 acc = 0;
  for (size_t k0 = 0; k0 < n; k0 += chunk) {
    int64_t s = 0;
    const size_t e = std::min(n, k0 + chunk);
    for (size_t k = k0; k < e; ++k) s += int64_t(a[k]) * b[k];
    acc += s;
  }
  return acc;
}
}  // namespace detail

// Exact dot products of every row of A with one row x (M values of i128).
inline void GemvDots(const Tensor& A, const Tensor& x, i128* out) {
  using namespace detail;
  const size_t M = A.Rows(), K = A.Pcols();
  const QU& sq = Qu(kScaleFormat);
  std::vector<int64_t> isx(A.Block() ? A.BlocksPerRow() : 0);
  for (size_t b = 0; b < isx.size(); ++b) isx[b] = QuDec(sq, x.Bscale(0, b));
#if defined(__AVX2__)
  if (IsI8(A.format()) && IsI8(x.format())) {
    std::vector<int8_t> xb(K);
    UnpackI8(x.format(), x.Row(0), K, xb.data());
    const int gmax = GroupLimit(A.format(), x.format());
    if (A.Width() == 4)
      DotsNarrowW<4, true>(A, xb.data(), isx, gmax, out);
    else
      DotsNarrowW<6, true>(A, xb.data(), isx, gmax, out);
    return;
  }
#endif
  if (!IsWide(A.format()) && !IsWide(x.format())) {
    std::vector<int16_t> xi(K);
    UnpackI16(x.format(), x.Row(0), K, xi.data());
#if defined(__AVX2__)
    const int gmax = GroupLimit(A.format(), x.format());
    switch (A.Width()) {
      case 4:
        DotsNarrowW<4, false>(A, xi.data(), isx, gmax, out);
        break;
      case 6:
        DotsNarrowW<6, false>(A, xi.data(), isx, gmax, out);
        break;
      default:
        DotsNarrowW<8, false>(A, xi.data(), isx, gmax, out);
    }
#else
    DotsNarrowPortable(A, xi, isx, out);
#endif
    return;
  }
  std::vector<int32_t> xw(K);
  DecodeRowI32(x, 0, xw.data());
  const size_t blk = A.Block() ? size_t(A.Block()) : K;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (size_t r = 0; r < M; ++r) {
    std::vector<int32_t> row(K);
    DecodeRowI32(A, r, row.data());
    i128 acc = 0;
    for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
      const i128 d = DotI32(row.data() + k0, xw.data() + k0, blk, 32768);
      // the product of the two block scales (MF16 lattice integers): |.| <=
      // 48126^2 < 2^32, exact in int64
      acc +=
          A.Block() ? d * i128(int64_t(QuDec(sq, A.Bscale(r, b))) * isx[b]) : d;
    }
    out[r] = acc;
  }
}

// y = Q_dst(alpha * A * x + beta * c). x is a length-K vector: 1 x K, or K x 1
// without blocks.
inline Tensor Gemv(const Tensor& A, const Tensor& x, const Options& opt = {},
                   const Tensor* c = nullptr) {
  if (x.Size() != A.Cols() || (x.Rows() != 1 && x.Cols() != 1))
    throw std::invalid_argument("GEMV needs a vector");
  Tensor xr;
  if (x.Rows() == 1)
    xr = x;
  else {
    if (x.Block()) throw std::invalid_argument("blocked vector must be 1 x K");
    xr = Tensor(1, x.Size(), x.format(), x.Scale());
    for (size_t i = 0; i < x.Size(); ++i) xr.Set(0, i, x.Get(i, 0));
  }
  if (c && (c->Rows() != A.Rows() || c->Cols() != 1))
    throw std::invalid_argument("GEMV dimensions");
  if (opt.kernel == Kernel::kReference || !detail::FastOk(A, xr))
    return ref::Gemm(A, xr, opt, c);
  std::vector<i128> dots(A.Rows());
  if (opt.alpha.M() != 0) GemvDots(A, xr, dots.data());
  return detail::Finalize(A, xr, dots, opt, c);
}
}  // namespace mf::core
#endif  // MF_CORE_GEMV_HPP_
