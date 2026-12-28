// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CPU GEMM: D = Q_dst(alpha * A * B^T + beta * C), exact accumulation, one rounding
// Needs mf.hpp, quant.hpp, gemv.hpp. Best with -O3 -march=native -fopenmp.
//
//   Tensor D = gemm(A, B);               // A: M x K, B: N x K, D: M x N
//   Tensor D = gemm(A, B, opt, &C);      // opt: output format/scale, alpha, beta (mf::Options)
//   gemm_float(A, B, Source::FP32, out); // FP32/FP16/BF16 output, one RNE rounding of the exact sum
//
// Integer paths (every Q/U pair, any K): B is decoded once into 16-column panels of int16 pairs,
// A is decoded per block of rows, and a 6x16 outer-product kernel (vpdpwssd/vpmaddwd) accumulates
// without horizontal sums. Exactness comes from bounds on the lattice integers:
//   - a lane takes 2 products per k-pair, so 2^31 / (2*Ka*Kb) pairs fit an int32 lane before the spill;
//   - block sums d_b (< 2^31) meet the scale product P = Isa*Isb (< 2^32) as d*(Ph*2^24 + Pl),
//     two 32x32->64 products into int64 accumulators that spill to int128 every 64 blocks.
// int8 (vpdpbusd, with AVX-VNNI) when both lattices fit int8, int16 otherwise, int32 for MF16. Operands the fast paths do not
// cover (blocks that are not multiples of 32, K = 0, no AVX2) go to mf::ref::gemm.
#ifndef MF_GEMM_HPP
#define MF_GEMM_HPP
#include "gemv.hpp"

namespace mf {
namespace detail {

// Float outputs from exact sums.
inline unsigned finalize_float(const Tensor& A, const Tensor& B, const std::vector<i128>& dots, Source to,
                               uint32_t* out) {
    const size_t N = B.rows();
    const int qdot = dot_exponent(A, B);
    unsigned flags = 0;
    const long long cnt = (long long)dots.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:flags)
#endif
    for (long long idx = 0; idx < cnt; ++idx) {
        i128 s = dots[size_t(idx)];
        bool neg = s < 0 || (!s && fast_minus_zero(A, size_t(idx) / N, B, size_t(idx) % N));
        Result r = out_float(mag128(s), neg, qdot, to);
        out[size_t(idx)] = r.code; flags |= r.flags;
    }
    return flags;
}

#if defined(__AVX2__)
inline constexpr int kMR = 6, kNR = 16;      // micro-tile: 6 rows x 16 columns, 12 int32 accumulators
inline constexpr size_t kMC = 8 * kMR;       // rows per unit: A tile = kMC x KO elements, lives in L2
inline constexpr size_t kNG = 4;             // 16-column panels per unit: 64 columns

// One micro-kernel call covers a segment: a stretch of one block (or of K when unblocked) short enough that
// the int32 lane accumulators cannot overflow. Segments never straddle blocks, so a segment has one scale.
struct Seg { size_t k0, len, b; };
inline std::vector<Seg> make_segs(size_t K, size_t blen, size_t span) {
    std::vector<Seg> v;
    for (size_t bk = 0, b = 0; bk < K; bk += blen, ++b)
        for (size_t k0 = bk, e = std::min(K, bk + blen); k0 < e; k0 += span) v.push_back({k0, std::min(span, e - k0), b});
    return v;
}

// B (N x K) packed into panels of 16 columns: words[p][k/step][col], `step` consecutive k per 32-bit word
// (2 int16 for the int16 path, 4 int8 for the int8 path). bsum holds, per segment and column, the sum of b
// (int8 path: removes the +128 bias of A); scales holds the block scale lattice per (panel, block, column).
template <bool I8>
struct PackedB {
    static constexpr size_t step = I8 ? 4 : 2;
    size_t K = 0, N = 0, panels = 0, nb = 0;
    aligned_vector<int32_t> words, bsum, scales;
};
template <bool I8>
inline PackedB<I8> pack_b(const Tensor& B, const std::vector<Seg>& segs) {
    PackedB<I8> p;
    p.K = B.pcols(); p.N = B.rows(); p.panels = (p.N + kNR - 1) / kNR; p.nb = B.blocks_per_row();
    p.words.assign(p.panels * (p.K / p.step) * kNR, 0);
    if (I8) p.bsum.assign(segs.size() * p.panels * kNR, 0);
    if (B.block()) p.scales.assign(p.panels * p.nb * kNR, 0);
    const QU& sq = qu(scale_format);
    const long long N = (long long)p.N;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        aligned_vector<typename std::conditional<I8, int8_t, int16_t>::type> row(p.K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long n = 0; n < N; ++n) {
            if constexpr (I8) unpack_i8(B.format(), B.row(size_t(n)), p.K, row.data());
            else unpack_i16(B.format(), B.row(size_t(n)), p.K, row.data());
            const size_t pn = size_t(n) / kNR, c = size_t(n) % kNR;
            int32_t* dst = p.words.data() + pn * (p.K / p.step) * kNR + c;
            const unsigned char* src = reinterpret_cast<const unsigned char*>(row.data());
            for (size_t k = 0; k < p.K / p.step; ++k) std::memcpy(&dst[k * kNR], src + 4 * k, 4);
            if (I8) for (size_t i = 0; i < segs.size(); ++i) {
                int32_t sum = 0;
                for (size_t k = segs[i].k0; k < segs[i].k0 + segs[i].len; ++k) sum += row[k];
                p.bsum[(i * p.panels + pn) * kNR + c] = sum;
            }
            for (size_t b = 0; b < p.nb && B.block(); ++b) p.scales[(pn * p.nb + b) * kNR + c] = qu_dec(sq, B.bscale(size_t(n), b));
        }
    }
    return p;
}

// 6 x 16 outer-product kernel over `len` elements of A (row pointers a[r], biased u8 on the int8 path).
template <bool I8>
inline void ukernel(const void* const* a, const int32_t* bp, size_t len, __m256i (&acc)[kMR][2]) {
    constexpr size_t step = PackedB<I8>::step;
    for (size_t k = 0; k < len / step; ++k) {
        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + k * kNR));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + k * kNR + 8));
#pragma GCC unroll 6
        for (int r = 0; r < kMR; ++r) {
            int32_t w; std::memcpy(&w, static_cast<const char*>(a[r]) + 4 * k, 4);
            const __m256i av = _mm256_set1_epi32(w);
            if constexpr (I8) {
#if defined(__AVXVNNI__)
                acc[r][0] = _mm256_dpbusd_avx_epi32(acc[r][0], av, b0);
                acc[r][1] = _mm256_dpbusd_avx_epi32(acc[r][1], av, b1);
#else
                static_assert(!I8, "the int8 kernel needs AVX-VNNI (-mavxvnni)");
#endif
            } else {
                acc[r][0] = dp(acc[r][0], av, b0);
                acc[r][1] = dp(acc[r][1], av, b1);
            }
        }
    }
}

// Exact partial sums of one micro-tile. Unblocked: int64 totals. Blocked: hi/lo int64 sums that spill to int128.
struct alignas(32) Tile {
    int64_t t64[kMR][kNR];
    int64_t lo[kMR][2][2][4], hi[kMR][2][2][4]; // [row][vec][even/odd][lane]
    i128 tot[kMR][kNR];
    int since_spill;
    void clear() { std::memset(static_cast<void*>(this), 0, sizeof(*this)); }
    void spill() {
        for (int r = 0; r < kMR; ++r) for (int v = 0; v < 2; ++v) for (int eo = 0; eo < 2; ++eo) for (int i = 0; i < 4; ++i) {
            tot[r][8 * v + 2 * i + eo] += i128(u128(i128(hi[r][v][eo][i])) << 24) + lo[r][v][eo][i];
            lo[r][v][eo][i] = 0; hi[r][v][eo][i] = 0;
        }
        since_spill = 0;
    }
};
inline void flush_plain(Tile& t, const __m256i (&acc)[kMR][2]) {
    for (int r = 0; r < kMR; ++r) for (int v = 0; v < 2; ++v) {
        __m256i* d = reinterpret_cast<__m256i*>(&t.t64[r][8 * v]);
        _mm256_store_si256(d, _mm256_add_epi64(_mm256_load_si256(d), _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc[r][v]))));
        _mm256_store_si256(d + 1, _mm256_add_epi64(_mm256_load_si256(d + 1), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc[r][v], 1))));
    }
}
// acc holds block sums d (int32 lanes); multiply by P = Isa*Isb exactly: d*Pl and d*Ph, |P| = Ph*2^24 + Pl.
// The signs of the two scales go onto d (vpsignd), so signed block scales cost two instructions.
inline void flush_scaled(Tile& t, const __m256i (&acc)[kMR][2], const int32_t (&isa)[kMR], const int32_t* isb16) {
    const __m256i mask = _mm256_set1_epi64x(0xFFFFFF);
    __m256i bsg[2], be[2], bo[2];
    for (int v = 0; v < 2; ++v) {
        bsg[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(isb16 + 8 * v));
        const __m256i ab = _mm256_abs_epi32(bsg[v]);
        be[v] = ab; bo[v] = _mm256_srli_epi64(ab, 32);
    }
    for (int r = 0; r < kMR; ++r) {
        const __m256i ia = _mm256_set1_epi32(isa[r]), iaa = _mm256_set1_epi32(isa[r] < 0 ? -isa[r] : isa[r]);
        for (int v = 0; v < 2; ++v) {
            const __m256i pe = _mm256_mul_epi32(iaa, be[v]), po = _mm256_mul_epi32(iaa, bo[v]);
            const __m256i d = _mm256_sign_epi32(_mm256_sign_epi32(acc[r][v], ia), bsg[v]);
            auto upd = [&](int eo, __m256i dd, __m256i pp) {
                __m256i* lo = reinterpret_cast<__m256i*>(t.lo[r][v][eo]);
                __m256i* hi = reinterpret_cast<__m256i*>(t.hi[r][v][eo]);
                _mm256_store_si256(lo, _mm256_add_epi64(_mm256_load_si256(lo), _mm256_mul_epi32(dd, _mm256_and_si256(pp, mask))));
                _mm256_store_si256(hi, _mm256_add_epi64(_mm256_load_si256(hi), _mm256_mul_epi32(dd, _mm256_srli_epi64(pp, 24))));
            };
            upd(0, d, pe); upd(1, _mm256_srli_epi64(d, 32), po);
        }
    }
}

// Exact dots of all A rows with all B rows on the integer lattices (int16 pairs, or int8 quads with vpdpbusd).
// Work units are (K slice) x (64-column group) x (48-row block), dynamically scheduled over all cores:
//   - the A block (48 x KO) is decoded once per unit into a thread-local tile that stays in L2;
//   - for a panel, B is read in segments (<= 8 KB) that sit in L1 while all 8 micro-tiles of the block use it;
//   - tile state (exact int64 / int128 partial sums) stays in a small per-thread array across K chunks;
//   - skinny problems split K: integer sums are exact, so the slices merge bit-exactly.
template <bool I8>
inline void dots_tiled(const Tensor& A, const Tensor& B, i128* dots) {
    using AT = typename std::conditional<I8, uint8_t, int16_t>::type;
    constexpr size_t step = PackedB<I8>::step;
    const size_t M = A.rows(), N = B.rows(), K = A.pcols(), nb = A.blocks_per_row();
    const int64_t prod = int64_t(qu(A.format()).kmax + (I8 ? 128 : 0)) * qu(B.format()).kmax;
    const size_t lim = size_t(std::max<int64_t>(1, INT32_MAX / (int64_t(step) * prod))) * step; // elements per lane bound
    const bool blk = A.block() != 0;
    const size_t blen = blk ? size_t(A.block()) : K;
    const size_t span = std::max<size_t>(8, std::min(blen, lim) / 8 * 8);
    const std::vector<Seg> segs = make_segs(K, blen, span);
    const PackedB<I8> pb = pack_b<I8>(B, segs);
    const QU& sq = qu(scale_format);
    const size_t KO = I8 ? 2048 : 1024; // elements per A chunk
    std::vector<size_t> chunk = {0};      // segment index where each chunk starts
    for (size_t i = 0, acc = 0; i < segs.size(); ++i) {
        if (acc >= KO) { chunk.push_back(i); acc = 0; }
        acc += segs[i].len;
    }
    chunk.push_back(segs.size());
    const size_t nch = chunk.size() - 1;
    const size_t mbn = (M + kMC - 1) / kMC, ngn = (pb.panels + kNG - 1) / kNG, units = mbn * ngn;
    const size_t S = k_slices(units, nch);
    std::vector<i128> part(S > 1 ? S * M * N : 0);
    size_t kc_max = 0;
    for (size_t c = 0; c < nch; ++c) {
        const Seg &f = segs[chunk[c]], &l = segs[chunk[c + 1] - 1];
        kc_max = std::max(kc_max, l.k0 + l.len - f.k0);
    }
    const long long total = (long long)(units * S);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        aligned_vector<AT> atile(kMC * kc_max);
        aligned_vector<AT> zero(kc_max, I8 ? AT(0x80) : AT(0));
        std::vector<Tile, AlignedAlloc<Tile, 64>> tiles(kNG * (kMC / kMR));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long u = 0; u < total; ++u) {
            const size_t s = size_t(u) / units, rem = size_t(u) % units, g = rem / mbn, mb = rem % mbn;
            const size_t m0 = mb * kMC, rows = std::min(kMC, M - m0), mts = (rows + kMR - 1) / kMR;
            const size_t p0 = g * kNG, p1 = std::min(pb.panels, p0 + kNG);
            i128* out = S > 1 ? part.data() + s * M * N : dots;
            for (size_t i = 0; i < (p1 - p0) * mts; ++i) tiles[i].clear();
            for (size_t c = nch * s / S; c < nch * (s + 1) / S; ++c) {
                const size_t sb = chunk[c], se = chunk[c + 1], kb = segs[sb].k0, kc = segs[se - 1].k0 + segs[se - 1].len - kb;
                for (size_t r = 0; r < rows; ++r) {
                    AT* d = atile.data() + r * kc;
                    if constexpr (I8) {
                        unpack_i8(A.format(), A.row(m0 + r) + kb * size_t(A.width()) / 8, kc, reinterpret_cast<int8_t*>(d));
                        for (size_t k = 0; k < kc; ++k) d[k] ^= 0x80; // int8 -> u8, bias 128
                    } else unpack_i16(A.format(), A.row(m0 + r) + kb * size_t(A.width()) / 8, kc, d);
                }
                for (size_t p = p0; p < p1; ++p) {
                    const int32_t* bp = pb.words.data() + p * (K / step) * kNR;
                    for (size_t i = sb; i < se; ++i) {
                        const Seg& sg = segs[i];
                        for (size_t mt = 0; mt < mts; ++mt) {
                            const void* a[kMR]; int32_t isa[kMR];
                            for (int r = 0; r < kMR; ++r) {
                                const size_t row = mt * kMR + size_t(r);
                                a[r] = row < rows ? atile.data() + row * kc + (sg.k0 - kb) : zero.data();
                            }
                            __m256i acc[kMR][2];
                            for (int r = 0; r < kMR; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_si256();
                            ukernel<I8>(a, bp + (sg.k0 / step) * kNR, sg.len, acc);
                            Tile& t = tiles[(p - p0) * mts + mt];
                            if (I8) for (int v = 0; v < 2; ++v) {
                                const __m256i corr = _mm256_slli_epi32(_mm256_load_si256(
                                    reinterpret_cast<const __m256i*>(pb.bsum.data() + (i * pb.panels + p) * kNR + 8 * v)), 7);
                                for (int r = 0; r < kMR; ++r) acc[r][v] = _mm256_sub_epi32(acc[r][v], corr);
                            }
                            if (blk) {
                                for (int r = 0; r < kMR; ++r) {
                                    const size_t row = m0 + mt * kMR + size_t(r);
                                    isa[r] = mt * kMR + size_t(r) < rows ? qu_dec(sq, A.bscale(row, sg.b)) : 0;
                                }
                                flush_scaled(t, acc, isa, pb.scales.data() + (p * nb + sg.b) * kNR);
                                if (++t.since_spill == 64) t.spill();
                            } else flush_plain(t, acc);
                        }
                    }
                }
            }
            for (size_t p = p0; p < p1; ++p) for (size_t mt = 0; mt < mts; ++mt) {
                Tile& t = tiles[(p - p0) * mts + mt];
                if (blk) t.spill();
                for (size_t r = 0; r < kMR && mt * kMR + r < rows; ++r)
                    for (size_t c = 0; c < kNR && p * kNR + c < N; ++c)
                        out[(m0 + mt * kMR + r) * N + p * kNR + c] = blk ? t.tot[r][c] : i128(t.t64[r][c]);
            }
        }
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

// Wide path (some operand is MF16): int32 lattices, int64 sums in runs of 2^15 elements.
inline void dots_wide(const Tensor& A, const Tensor& B, i128* dots) {
    const size_t M = A.rows(), N = B.rows(), K = A.pcols();
    const QU& sq = qu(scale_format);
    std::vector<int32_t> bw(N * K);
    for (size_t n = 0; n < N; ++n) decode_row_i32(B, n, bw.data() + n * K);
    const size_t blk = A.block() ? size_t(A.block()) : K;
    const long long rows = (long long)M;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<int32_t> row(K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long r = 0; r < rows; ++r) {
            decode_row_i32(A, size_t(r), row.data());
            for (size_t n = 0; n < N; ++n) {
                i128 acc = 0;
                for (size_t b = 0, k0 = 0; k0 < K; ++b, k0 += blk) {
                    i128 d = dot_i32(row.data() + k0, bw.data() + n * K + k0, blk, 32768);
                    acc += A.block() ? d * (int64_t(qu_dec(sq, A.bscale(size_t(r), b))) * qu_dec(sq, B.bscale(n, b))) : d;
                }
                dots[size_t(r) * N + n] = acc;
            }
        }
    }
}
// The decode-once kernel wins for up to 8 vectors without blocks and up to 4 with blocks (measured: beyond
// that it ties or loses to the tiled GEMM; with blocks the per-vector scale application dominates).
inline size_t multi_max(const Tensor& A) { return A.block() ? 4 : 8; }

// The integer kernel an operand pair runs on.
enum class Path { Int8, Int16, Int32, Reference };
inline Path select_path(const Tensor& A, const Tensor& B) {
    if (!fast_ok(A, B)) return Path::Reference;
    if (is_wide(A.format()) || is_wide(B.format())) return Path::Int32;
#if defined(__AVXVNNI__)
    if (is_i8(A.format()) && is_i8(B.format())) return Path::Int8;
#endif
#if defined(__AVX2__)
    return Path::Int16;
#else
    return Path::Reference;
#endif
}
inline const char* path_name(Path p) {
    static const char* n[] = {"int8", "int16", "int32", "reference"};
    return n[int(p)];
}
// Exact sums on the integer paths. Returns false when the operands need the reference path (see select_path).
inline bool compute_dots(const Tensor& A, const Tensor& B, std::vector<i128>& dots) {
    const Path p = select_path(A, B);
    if (p == Path::Reference) return false;
    const Tensor &a = A, &b = B;
    dots.assign(A.rows() * B.rows(), 0);
    if (b.rows() == 1) { gemv_dots(a, b, dots.data()); return true; }
#if defined(__AVX2__)
    if (b.rows() <= multi_max(a) && p != Path::Int32) {   // batch decode: decode each row once for all vectors
#if defined(__AVXVNNI__)
        if (p == Path::Int8) { dots_multi<true>(a, b, dots.data()); return true; }
#endif
        dots_multi<false>(a, b, dots.data()); return true;
    }
#endif
    switch (p) {
#if defined(__AVXVNNI__)
    case Path::Int8: dots_tiled<true>(a, b, dots.data()); return true;
#endif
#if defined(__AVX2__)
    case Path::Int16: dots_tiled<false>(a, b, dots.data()); return true;
#endif
    default: dots_wide(a, b, dots.data()); return true;
    }
}
} // detail

inline Tensor gemm(const Tensor& A, const Tensor& B, const Options& opt = {}, const Tensor* C = nullptr) {
    ref::check_gemm(A, B, C);
    std::vector<i128> dots;
    if (opt.kernel == Kernel::Reference || !detail::compute_dots(A, B, dots)) return ref::gemm(A, B, opt, C);
    return detail::finalize(A, B, dots, opt, C);
}
// FP output (alpha = 1, no C): the exact sum rounded once (RNE) into FP16/BF16/FP32 bits.
inline unsigned gemm_float(const Tensor& A, const Tensor& B, Source to, uint32_t* out) {
    ref::check_gemm(A, B, nullptr);
    std::vector<i128> dots;
    if (!detail::compute_dots(A, B, dots)) return ref::gemm_float(A, B, to, out);
    return detail::finalize_float(A, B, dots, to, out);
}
inline unsigned gemm_f32(const Tensor& A, const Tensor& B, float* out) {
    static_assert(sizeof(float) == 4, "float must be binary32");
    std::vector<uint32_t> words(A.rows() * B.rows());
    const unsigned flags = gemm_float(A, B, Source::FP32, words.data());
    std::memcpy(out, words.data(), words.size() * sizeof(float));
    return flags;
}
} // namespace mf
#endif // MF_GEMM_HPP
