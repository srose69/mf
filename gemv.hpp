// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CPU GEMV: y = Q_dst(alpha * A * x + beta * c), exact accumulation, one rounding
// Needs mf.hpp, quant.hpp. Best with -O3 -march=native -fopenmp (AVX2, AVX-VNNI, OpenMP).
//
//   Tensor y = gemv(A, x);            // A: M x K, x: 1 x K (or K x 1 without blocks), y: M x 1
//   Tensor y = gemv(A, x, opt, &c);   // opt: output format and scale, alpha, beta (as in mf::Options)
//
// Integer path: every Q/U pair, any K (tails are zero-padded), blocks of 32/64/128/..., signed block scales.
// Narrow formats (MF4/6/8, |I| <= 1184): int16 lattices with vpmaddwd/vpdpwssd; MF16: int32 with int64 sums.
// Blocks that are not multiples of 32, K = 0 and CPUs without AVX2 go to mf::ref::gemm.
#ifndef MF_GEMV_HPP
#define MF_GEMV_HPP
#include "quant.hpp"

namespace mf {
namespace detail {

// ---------------------------------------------------------------- applicability check and shared tail
// Integer path applies to every Q/U pair with K > 0 and block a multiple of 32 (or no blocks).
// K tails need no code: tensors are stored padded to pcols() with zero codes (lattice 0).
inline bool fast_ok(const Tensor& A, const Tensor& B) {
    if (A.cols() == 0 || A.block() != B.block()) return false;
    return !A.block() || A.block() % 32 == 0;
}
inline bool is_wide(Format f) { return qu(f).kmax > 32767; }
// Exponent of the dot: value = acc * 2^qdot.
inline int dot_exponent(const Tensor& A, const Tensor& B) {
    int q = A.scale() - lattice_h(A.format()) + B.scale() - lattice_h(B.format());
    return A.block() ? q - 2 * scale_h : q;
}
// -0 if every product is zero and negative (sign rule of zero sums); called only when the exact sum is 0.
inline bool fast_minus_zero(const Tensor& A, size_t i, const Tensor& B, size_t j) {
    const QU &qa = qu(A.format()), &qb = qu(B.format()), &sq = qu(scale_format);
    const size_t K = A.cols();
    if (!K) return false;
    for (size_t k = 0; k < K; ++k) {
        uint32_t a = A.get(i * K + k), b = B.get(j * K + k);
        if (qu_mag(qa, a) && qu_mag(qb, b)) return false;
        bool s = ((a & qa.sign) != 0) ^ ((b & qb.sign) != 0);
        if (A.block()) {
            const size_t blk = size_t(A.block());
            s ^= ((A.bscale(i, k / blk) & sq.sign) != 0) ^ ((B.bscale(j, k / blk) & sq.sign) != 0);
        }
        if (!s) return false;
    }
    return true;
}
// Exact sums dots[M*N] -> output tensor (alpha, beta, C, formats, flags as in ref::gemm).
inline Tensor finalize(const Tensor& A, const Tensor& B, const std::vector<i128>& dots, const Options& opt,
                       const Tensor* C) {
    const size_t M = A.rows(), N = B.rows(), K = A.cols();
    const Format f = opt.out == Format::Same ? A.format() : opt.out;
    Tensor y(M, N, f, opt.scale);
    if (!y.size()) return y;
    const int qdot = dot_exponent(A, B);
    const bool used = opt.alpha.m() != 0 && K != 0;
    std::vector<uint32_t> codes(y.size());
    unsigned flags = 0;
    const long long cnt = (long long)y.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:flags)
#endif
    for (long long idx = 0; idx < cnt; ++idx) {
        Dot d;
        if (used) {
            d.sum = dots[size_t(idx)];
            d.neg = d.sum < 0 || (!d.sum && fast_minus_zero(A, size_t(idx) / N, B, size_t(idx) % N));
        }
        Result r = finish(d, qdot, opt, f, C, size_t(idx), used);
        codes[size_t(idx)] = r.code; flags |= r.flags;
    }
    for_row_chunks(y, [&](size_t r, size_t c0, size_t len) {
        pack_run(y.row(r) + c0 * size_t(y.width()) / 8, y.width(), len, [&](size_t i) { return codes[r * N + c0 + i]; });
    });
    y.flags = flags;
    return y;
}

// ---------------------------------------------------------------- dot products on integer lattices
// Flush limit: groups of 32 elements whose TOTAL (all lanes) is still safe in int32, so the lanes can be
// reduced in int32 with hadd and only the result widens: 32 * Ka * Kb * groups < 2^31.
inline int group_limit(Format a, Format b) {
    int64_t p = int64_t(qu(a).kmax) * qu(b).kmax * 32;
    return int(std::max<int64_t>(1, INT32_MAX / p));
}
// Slices along K for skinny problems: integer sums are exact, so partial sums merge bit-exactly.
inline size_t k_slices(size_t tasks, size_t units) {
    const size_t want = size_t(thread_count()) * 6;
    if (tasks >= want || units < 2) return 1;
    return std::min(units, (want + tasks - 1) / tasks);
}

#if defined(__AVX2__)
inline __m256i dp(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}
// int8 lattices (kmax <= 127): |a| as u8 and sign(a)*x as s8, so one vpdpbusd does 32 products.
inline __m256i dp8(__m256i acc, __m256i a, __m256i x) {
    const __m256i ua = _mm256_sign_epi8(a, a), sx = _mm256_sign_epi8(x, a);
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, ua, sx);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ua, sx), _mm256_set1_epi16(1)));
#endif
}
inline int32_t hsum1(__m256i v) { // eight int32 -> one int32 (caller guarantees the total fits)
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_hadd_epi32(t, t);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(t, t));
}
// Four rows at once: three hadd's turn four accumulators into four totals, no per-row shuffles.
inline __m128i hsum4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
template <int R>
inline void flush_rows(__m256i (&v)[R], int64_t (&d)[R]) {
    if constexpr (R == 4) {
        alignas(16) int32_t t[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(t), hsum4(v[0], v[1], v[2], v[3]));
        for (int r = 0; r < 4; ++r) d[r] += t[r];
    } else {
        for (int r = 0; r < R; ++r) d[r] += hsum1(v[r]);
    }
    for (int r = 0; r < R; ++r) v[r] = _mm256_setzero_si256();
}
// R weight rows against one vector over groups [gbeg, gend). Lane = int16 pairs (Lane16) or int8 quads.
// Blk: per-block sums times the scale product Isa*Isx (block b starts at group b*gpb).
template <int W, int R, bool Blk, bool I8>
inline void rows_dot(const simd::Ctx& c, const uint8_t* const* rp, const uint16_t* const* bp, const void* xv,
                     const int64_t* isx, size_t gbeg, size_t gend, size_t gpb, int gmax, const QU& sq, i128* out) {
    const size_t nblk = (gend - gbeg) / gpb;
    i128 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = 0;
    for (size_t b = 0; b < nblk; ++b) {
        __m256i v[R];
        int64_t d[R];
        for (int r = 0; r < R; ++r) { v[r] = _mm256_setzero_si256(); d[r] = 0; }
        int cnt = 0;
        const size_t g0 = gbeg + b * gpb;
        for (size_t g = g0; g < g0 + gpb; ++g) {
            if constexpr (I8) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(static_cast<const int8_t*>(xv) + g * 32));
                for (int r = 0; r < R; ++r) v[r] = dp8(v[r], simd::load32i8<W>(c, rp[r] + g * 4 * W), x);
            } else {
                const int16_t* xi = static_cast<const int16_t*>(xv);
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi + g * 32));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi + g * 32 + 16));
                for (int r = 0; r < R; ++r) {
                    __m256i a0, a1;
                    simd::load32<W>(c, rp[r] + g * 4 * W, a0, a1);
                    v[r] = dp(dp(v[r], a0, x0), a1, x1);
                }
            }
            if (++cnt == gmax) { flush_rows<R>(v, d); cnt = 0; }
        }
        flush_rows<R>(v, d);
        for (int r = 0; r < R; ++r) {
            if (Blk) acc[r] += i128(d[r]) * (int64_t(qu_dec(sq, bp[r][g0 / gpb])) * isx[g0 / gpb]);
            else acc[r] += d[r];
        }
    }
    for (int r = 0; r < R; ++r) out[r] = acc[r];
}
// All rows of A against x, split into (row quad) x (K slice) tasks scheduled dynamically (P/E cores differ).
template <int W, bool I8>
inline void dots_narrow_w(const Tensor& A, const void* xv, const std::vector<int64_t>& isx, int gmax, i128* out) {
    const size_t M = A.rows(), K = A.pcols(), groups = K / 32, rowb = A.row_bytes();
    const bool blk = A.block() != 0;
    const size_t gpb = blk ? size_t(A.block()) / 32 : groups;
    const simd::Ctx c = simd::make_ctx(A.format());
    const QU& sq = qu(scale_format);
    const size_t nq = (M + 3) / 4, unit = blk ? gpb : 64, units = (groups + unit - 1) / unit;
    const size_t S = k_slices(nq, units);
    std::vector<i128> part(S > 1 ? S * M : 0);
    const long long tasks = (long long)(nq * S);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (long long t = 0; t < tasks; ++t) {
        const size_t s = size_t(t) / nq, q = size_t(t) % nq, r0 = q * 4, rows = std::min<size_t>(4, M - r0);
        const size_t gb = s * units / S * unit, ge = std::min(groups, (s + 1) * units / S * unit);
        i128* dst = S > 1 ? part.data() + s * M + r0 : out + r0;
        auto run = [&](size_t r, auto rt) {
            constexpr int R = decltype(rt)::value;
            const uint8_t* rp[R]; const uint16_t* bp[R];
            for (int i = 0; i < R; ++i) { rp[i] = A.data() + (r + size_t(i)) * rowb; bp[i] = blk ? A.block_scales_row(r + size_t(i)) : nullptr; }
            const size_t g_per = blk ? gpb : ge - gb;
            if (blk) rows_dot<W, R, true, I8>(c, rp, bp, xv, isx.data(), gb, ge, g_per, gmax, sq, dst + (r - r0));
            else rows_dot<W, R, false, I8>(c, rp, bp, xv, isx.data(), gb, ge, g_per, gmax, sq, dst + (r - r0));
        };
        if (rows == 4) run(r0, std::integral_constant<int, 4>{});
        else for (size_t i = 0; i < rows; ++i) run(r0 + i, std::integral_constant<int, 1>{});
    }
    if (S > 1) {
        for (size_t r = 0; r < M; ++r) { i128 a = 0; for (size_t s = 0; s < S; ++s) a += part[s * M + r]; out[r] = a; }
    }
}
#endif

#if defined(__AVX2__)
// Small N (batch decode, 2..16 vectors): one row is decoded ONCE per group of 32 weights and dotted with NV
// activation vectors held in registers/L1 as xg[g][nv][32]; no int16 tile is ever written. NV in {1,2,4,8}.
// Reduction: hsum4 over four vectors at a time (the accumulators of different vectors are the four inputs).
template <int NV>
inline void flush_vecs(__m256i (&v)[NV], int64_t (&d)[NV]) {
    for (int n = 0; n < NV; n += 4) {
        if constexpr (NV >= 4) {
            alignas(16) int32_t t[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t), hsum4(v[n], v[n + 1], v[n + 2], v[n + 3]));
            for (int i = 0; i < 4; ++i) d[n + i] += t[i];
        } else {
            for (int i = 0; i < NV; ++i) d[i] += hsum1(v[i]);
        }
    }
    for (int n = 0; n < NV; ++n) v[n] = _mm256_setzero_si256();
}
template <int W, int NV, bool Blk, bool I8>
inline void multi_row(const simd::Ctx& c, const uint8_t* rp, const uint16_t* bp, const void* xg, const int64_t* isx,
                      size_t nb, size_t gbeg, size_t gend, size_t gpb, int gmax, const QU& sq, i128* out) {
    const size_t nblk = (gend - gbeg) / gpb;
    i128 acc[NV];
    for (int n = 0; n < NV; ++n) acc[n] = 0;
    for (size_t b = 0; b < nblk; ++b) {
        __m256i v[NV];
        int64_t d[NV];
        for (int n = 0; n < NV; ++n) { v[n] = _mm256_setzero_si256(); d[n] = 0; }
        int cnt = 0;
        const size_t g0 = gbeg + b * gpb;
        for (size_t g = g0; g < g0 + gpb; ++g) {
            if constexpr (I8) {
                const __m256i a = simd::load32i8<W>(c, rp + g * 4 * W), ua = _mm256_sign_epi8(a, a);
                const int8_t* x = static_cast<const int8_t*>(xg) + g * NV * 32;
                for (int n = 0; n < NV; ++n) {
                    const __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + n * 32)), a);
#if defined(__AVXVNNI__)
                    v[n] = _mm256_dpbusd_avx_epi32(v[n], ua, sx);
#else
                    v[n] = _mm256_add_epi32(v[n], _mm256_madd_epi16(_mm256_maddubs_epi16(ua, sx), _mm256_set1_epi16(1)));
#endif
                }
            } else {
                __m256i a0, a1;
                simd::load32<W>(c, rp + g * 4 * W, a0, a1);
                const int16_t* x = static_cast<const int16_t*>(xg) + g * NV * 32;
                for (int n = 0; n < NV; ++n)
                    v[n] = dp(dp(v[n], a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + n * 32))), a1,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + n * 32 + 16)));
            }
            if (++cnt == gmax) { flush_vecs<NV>(v, d); cnt = 0; }
        }
        flush_vecs<NV>(v, d);
        if (Blk) {
            const int64_t ia = qu_dec(sq, bp[g0 / gpb]);
            for (int n = 0; n < NV; ++n) acc[n] += i128(d[n]) * (ia * isx[size_t(n) * nb + g0 / gpb]);
        } else {
            for (int n = 0; n < NV; ++n) acc[n] += d[n];
        }
    }
    for (int n = 0; n < NV; ++n) out[n] = acc[n];
}
// One packed group of NV activation vectors (zero padded): xg[g][nv][32], block scales isx[nv][nb].
template <class XT>
struct VecChunk { size_t n0 = 0, real = 0; int nv = 0; std::vector<XT> xg; std::vector<int64_t> isx; };
template <int W, bool I8, class XT>
inline void multi_one(const VecChunk<XT>& ch, const simd::Ctx& c, const uint8_t* rp, const uint16_t* bp, size_t nb,
                      size_t gb, size_t ge, size_t gpb, int gmax, const QU& sq, i128* res) {
    const bool blk = bp != nullptr;
    const void* xg = ch.xg.data();
    const int64_t* isx = ch.isx.data();
#define MF_CASE(NVV) case NVV: \
        if (blk) multi_row<W, NVV, true, I8>(c, rp, bp, xg, isx, nb, gb, ge, gpb, gmax, sq, res); \
        else multi_row<W, NVV, false, I8>(c, rp, bp, xg, isx, nb, gb, ge, gpb, gmax, sq, res); \
        break;
    switch (ch.nv) { MF_CASE(8) MF_CASE(4) MF_CASE(2) MF_CASE(1) }
#undef MF_CASE
}
// dots[m * N + n] for 2 <= N <= 16 on the integer lattices (int16, or int8 when both fit).
template <bool I8>
inline void dots_multi(const Tensor& A, const Tensor& B, i128* dots) {
    using XT = typename std::conditional<I8, int8_t, int16_t>::type;
    const size_t M = A.rows(), N = B.rows(), K = A.pcols(), groups = K / 32, rowb = A.row_bytes(), nb = A.blocks_per_row();
    const bool blk = A.block() != 0;
    const size_t gpb = blk ? size_t(A.block()) / 32 : groups;
    const simd::Ctx c = simd::make_ctx(A.format());
    const QU& sq = qu(scale_format);
    const int gmax = group_limit(A.format(), B.format());
    // vector chunks: 8, then the smallest NV in {1,2,4,8} covering the rest (padding vectors are zero)
    std::vector<VecChunk<XT>> chunks;
    std::vector<XT> row(K);
    for (size_t n0 = 0; n0 < N;) {
        const size_t left = N - n0;
        const int nv = left > 4 ? 8 : left > 2 ? 4 : int(left);
        VecChunk<XT> ch;
        ch.n0 = n0; ch.real = std::min<size_t>(left, size_t(nv)); ch.nv = nv;
        ch.xg.assign(groups * size_t(nv) * 32, 0);
        if (blk) ch.isx.assign(size_t(nv) * nb, 0);
        for (size_t n = 0; n < ch.real; ++n) {
            if constexpr (I8) unpack_i8(B.format(), B.row(n0 + n), K, row.data());
            else unpack_i16(B.format(), B.row(n0 + n), K, row.data());
            for (size_t g = 0; g < groups; ++g) std::memcpy(ch.xg.data() + (g * size_t(nv) + n) * 32, row.data() + g * 32, 32 * sizeof(XT));
            for (size_t b = 0; blk && b < nb; ++b) ch.isx[n * nb + b] = qu_dec(sq, B.bscale(n0 + n, b));
        }
        n0 += ch.real;
        chunks.push_back(std::move(ch));
    }
    const size_t unit = blk ? gpb : 64, units = (groups + unit - 1) / unit;
    const size_t S = k_slices(M * chunks.size(), units);
    std::vector<i128> part(S > 1 ? S * M * N : 0);
    const long long tasks = (long long)(M * chunks.size() * S);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (long long t = 0; t < tasks; ++t) {
        const size_t s = size_t(t) / (M * chunks.size()), rem = size_t(t) % (M * chunks.size());
        const VecChunk<XT>& ch = chunks[rem / M];
        const size_t m = rem % M;
        const size_t gb = s * units / S * unit, ge = std::min(groups, (s + 1) * units / S * unit);
        if (ge <= gb) continue;
        i128 res[8];
        const uint8_t* rp = A.data() + m * rowb;
        const uint16_t* bp = blk ? A.block_scales_row(m) : nullptr;
        const size_t g_per = blk ? gpb : ge - gb;
        if (I8) {
            if (A.width() == 4) multi_one<4, I8>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
            else multi_one<6, I8>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
        } else {
            switch (A.width()) {
            case 4: multi_one<4, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res); break;
            case 6: multi_one<6, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res); break;
            default: multi_one<8, false>(ch, c, rp, bp, nb, gb, ge, g_per, gmax, sq, res);
            }
        }
        i128* dst = S > 1 ? part.data() + s * M * N : dots;
        for (size_t n = 0; n < ch.real; ++n) dst[m * N + ch.n0 + n] = res[n];
    }
    if (S > 1) {
        const long long cnt = (long long)(M * N);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long i = 0; i < cnt; ++i) { i128 a = 0; for (size_t s = 0; s < S; ++s) a += part[s * M * N + size_t(i)]; dots[size_t(i)] = a; }
    }
}
#endif

// Portable path for int16 lattices: unpack a row, then reduce it in scalar code.
inline void dots_narrow_portable(const Tensor& A, const std::vector<int16_t>& xi, const std::vector<int64_t>& isx,
                                 i128* out) {
    const size_t M = A.rows(), K = A.pcols(), rowb = A.row_bytes();
    const size_t blk = A.block() ? size_t(A.block()) : K;
    const QU& sq = qu(scale_format);
    const long long rows = (long long)M;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (long long r = 0; r < rows; ++r) {
        std::vector<int16_t> row(K);
        unpack_i16(A.format(), A.data() + size_t(r) * rowb, K, row.data());
        i128 acc = 0;
        for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
            int64_t d = 0;
            for (size_t k = k0; k < k0 + blk; ++k) d += int64_t(row[k]) * xi[k];
            acc += A.block() ? i128(d) * (int64_t(qu_dec(sq, A.bscale(size_t(r), b))) * isx[b]) : i128(d);
        }
        out[r] = acc;
    }
}

// Wide path (at least one operand is MF16): int32 lattices, int64 sums in runs of up to 2^15 elements.
inline void decode_row_i32(const Tensor& t, size_t row, int32_t* dst) { // pcols() values
    unpack_i32(t.format(), t.row(row), t.pcols(), dst);
}
inline i128 dot_i32(const int32_t* a, const int32_t* b, size_t n, size_t chunk) {
    i128 acc = 0;
    for (size_t k0 = 0; k0 < n; k0 += chunk) {
        int64_t s = 0;
        const size_t e = std::min(n, k0 + chunk);
        for (size_t k = k0; k < e; ++k) s += int64_t(a[k]) * b[k];
        acc += s;
    }
    return acc;
}
} // detail

// Exact dot products of every row of A with one row x (M values of i128).
inline void gemv_dots(const Tensor& A, const Tensor& x, i128* out) {
    using namespace detail;
    const size_t M = A.rows(), K = A.pcols();
    const QU& sq = qu(scale_format);
    std::vector<int64_t> isx(A.block() ? A.blocks_per_row() : 0);
    for (size_t b = 0; b < isx.size(); ++b) isx[b] = qu_dec(sq, x.bscale(0, b));
#if defined(__AVX2__)
    if (is_i8(A.format()) && is_i8(x.format())) {
        std::vector<int8_t> xb(K);
        unpack_i8(x.format(), x.row(0), K, xb.data());
        const int gmax = group_limit(A.format(), x.format());
        if (A.width() == 4) dots_narrow_w<4, true>(A, xb.data(), isx, gmax, out); else dots_narrow_w<6, true>(A, xb.data(), isx, gmax, out);
        return;
    }
#endif
    if (!is_wide(A.format()) && !is_wide(x.format())) {
        std::vector<int16_t> xi(K);
        unpack_i16(x.format(), x.row(0), K, xi.data());
#if defined(__AVX2__)
        const int gmax = group_limit(A.format(), x.format());
        switch (A.width()) {
        case 4: dots_narrow_w<4, false>(A, xi.data(), isx, gmax, out); break;
        case 6: dots_narrow_w<6, false>(A, xi.data(), isx, gmax, out); break;
        default: dots_narrow_w<8, false>(A, xi.data(), isx, gmax, out);
        }
#else
        dots_narrow_portable(A, xi, isx, out);
#endif
        return;
    }
    std::vector<int32_t> xw(K);
    decode_row_i32(x, 0, xw.data());
    const size_t blk = A.block() ? size_t(A.block()) : K;
    const long long rows = (long long)M;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (long long r = 0; r < rows; ++r) {
        std::vector<int32_t> row(K);
        decode_row_i32(A, size_t(r), row.data());
        i128 acc = 0;
        for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
            i128 d = dot_i32(row.data() + k0, xw.data() + k0, blk, 32768);
            acc += A.block() ? d * (int64_t(qu_dec(sq, A.bscale(size_t(r), b))) * isx[b]) : d;
        }
        out[r] = acc;
    }
}

// y = Q_dst(alpha * A * x + beta * c). x is a length-K vector: 1 x K, or K x 1 without blocks.
inline Tensor gemv(const Tensor& A, const Tensor& x, const Options& opt = {}, const Tensor* c = nullptr) {
    if (x.size() != A.cols() || (x.rows() != 1 && x.cols() != 1)) throw std::invalid_argument("GEMV needs a vector");
    Tensor xr;
    if (x.rows() == 1) xr = x;
    else {
        if (x.block()) throw std::invalid_argument("blocked vector must be 1 x K");
        xr = Tensor(1, x.size(), x.format(), x.scale());
        for (size_t i = 0; i < x.size(); ++i) xr.set(0, i, x.get(i, 0));
    }
    if (c && (c->rows() != A.rows() || c->cols() != 1)) throw std::invalid_argument("GEMV dimensions");
    if (opt.kernel == Kernel::Reference || !detail::fast_ok(A, xr)) return ref::gemm(A, xr, opt, c);
    std::vector<i128> dots(A.rows());
    if (opt.alpha.m() != 0) gemv_dots(A, xr, dots.data());
    return detail::finalize(A, xr, dots, opt, c);
}
} // namespace mf
#endif // MF_GEMV_HPP
