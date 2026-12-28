// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CUDA GEMM: tiled exact kernels (dp4a and int64), split-K, dispatch over all paths
// Requires mf.hpp and gemv.cuh. Same contract as gemv.cuh: D = A * B^T, exact accumulation,
// bit-identical to mf::ref::gemm (alpha = 1, beta = 0) and mf::ref::gemm_float.
//
// Kernel per operand pair (chosen by gemm_out):
//   K = 0                          k_empty (gemv.cuh): writes the zero result
//   MF4/6/8 x MF4/6/8, N <= 8      k_gemv (gemv.cuh): one weight row per lane, x in shared, split-K over y
//                                  (falls through to the rows below when the x segments do not fit shared memory)
//   MF4/6/8 x MF4/6/8, N > 8, unblocked
//       N >= 64                    k_prep (A and B) + k_gemm_pp: compute-bound dp4a kernel on prepared tiles
//       N < 64                     k_prep_b + k_gemm64: dp4a tile kernel, A decoded in the loader, B prepared
//   MF4/6/8 x MF4/6/8, N > 8, blocked
//       N >= 64, d_b fits int32    k_prep + k_prep_scales + k_gemm_ppb: prepared tiles with scale lattice arrays
//       otherwise                  k_prep_b + k_gemm: small-tile dp4a kernel with the block scale in the epilogue
//   any MF16 operand               k_gemm_wide: int32 lattice in shared, mad.wide into int64, int128 beyond
// The dp4a kernels differ in the slices of the operands: (kmax <= 127 x kmax <= 127), MF4-Q/U and MF6-U pairs, take 1 dp4a
// per 4 MACs; (kmax <= 127 x wide), MF6-Q and MF8-Q/U against them in either order, take 2; (wide x wide) take 4, both sliced 7 + 7 bits.
//
// k_gemm: 256 threads = 16 x 16, register tile RM x RN per thread, K chunk of 32 elements, blocked operands only.
//   Loader threads (A: 0..TM-1, B: 128..128+TN-1) take one group of 32 elements: A is decoded to slice words
//   ([k/4][row] words in shared, double buffered, one barrier per chunk), the slice words of B come from k_prep_b;
//   the inner loop is dp4a on shared words only. Shared reads: A words are broadcast across tx, B words are
//   consecutive across tx, stores are consecutive across rows.
//   Per block d_b = acc0 + acc1*2^7 + acc2*2^14, then d_b * (Isa*Isb) is added exactly with the
//   (pl, ph) split (dev::block_apply); (c0, c1) are folded into int128 every 128 blocks.
//   Unblocked operands run on k_gemm64 / k_gemm_pp, where the int32 slice sums are folded into int64 every
//   KArgs::flush chunks.
// Grid: x = N tiles, y = M tiles, z = K splits (>= 4 blocks per SM when K allows); partials are exact
//   int128 reduced by k_reduce, so split-K is bit-exact.
#ifndef MF_GEMM_CUH
#define MF_GEMM_CUH
#include "gemv.cuh"

namespace mf { namespace cuda {

#ifdef __CUDACC__
namespace dev {
// Vector shared load of N consecutive words (ld.shared.v4 / v2 / 32): one instruction per register-tile row.
template <int N>
__device__ __forceinline__ void ld_sh(const int32_t* p, int32_t (&o)[N]) {
    if constexpr (N == 4) { int4 v = *reinterpret_cast<const int4*>(p); o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }
    else if constexpr (N == 2) { int2 v = *reinterpret_cast<const int2*>(p); o[0] = v.x; o[1] = v.y; }
    else { o[0] = *p; }
}
} // dev
// B (activations) decoded once per call: [n][group][slice][8 words], so the tile kernel streams slice words
// with 128-bit loads instead of re-decoding the same codes in every M tile.
template <int SB>
__global__ void __launch_bounds__(256) k_prep_b(const KArgs a, uint32_t* out) {
    __shared__ unsigned short lutB[256];
    lutB[threadIdx.x] = a.lutB[threadIdx.x];
    __syncthreads();
    const uint32_t ng = a.Kp >> 5;
    const size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= size_t(a.N) * ng) return;
    const size_t n = t / ng, g = t % ng;
    uint32_t w[8], o[SB][8];
    dev::load_group_rt(dev::gptr(a.b, uint32_t(n), uint32_t(g), a.ng, a.gbB), a.wb, w);
    dev::decode_group_rt<SB>(w, a.wb, lutB, o);
#pragma unroll
    for (int s = 0; s < SB; ++s) {
        uint4* p = reinterpret_cast<uint4*>(out + ((n * ng + g) * SB + s) * 8);
        p[0] = make_uint4(o[s][0], o[s][1], o[s][2], o[s][3]);
        p[1] = make_uint4(o[s][4], o[s][5], o[s][6], o[s][7]);
    }
}

template <int SA, int SB, bool WD, int RM, int RN>
__global__ void __launch_bounds__(256) k_gemm(const KArgs a) {
    constexpr int TM = 16 * RM, TN = 16 * RN, NACC = SA + SB - 1;
    static_assert(TM <= 128 && TN <= 128, "loader roles");
    __shared__ __align__(16) int32_t As[2][SA][8][TM];
    __shared__ __align__(16) int32_t Bs[2][SB][8][TN];
    __shared__ unsigned short lutA[256];
    __shared__ int32_t sSA[32], sSD[32];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    lutA[t] = a.lutA[t];
    if (t < 32) { sSA[t] = a.qs.A[t]; sSD[t] = a.qs.D[t]; }
    dev::Mf4Tab tab4{};
    if (SA == 1 && a.wa == 4) tab4 = dev::mf4_tab(a.qa);
    __syncthreads();   // lut / scale tables are read by other threads
    const uint32_t m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    const uint32_t nch = a.Kp >> 5, nbk = a.block >> 5;
    const uint32_t cb = blockIdx.z * a.cps, ce = min(nch, cb + a.cps);
    const bool la = t < TM, lb = t >= 128 && t < 128 + TN;
    const int ra = t, rb = t - 128;
    const bool va = la && m0 + ra < a.M, vb = lb && n0 + rb < a.N;
    const uint8_t* pa = dev::gptr(a.a, va ? m0 + ra : 0, 0, a.ng, a.gbA);
    const uint4* pb = reinterpret_cast<const uint4*>(a.bp) + (vb ? size_t(n0 + rb) * nch * SB * 2 : 0);   // decoded B row
    const size_t stepA = size_t(a.gbA) * 32;   // bytes between consecutive groups of one row (tile layout)

    int32_t acc[RM][RN][NACC];
    int64_t c0[RM][RN], c1[RM][RN];
    i128 big[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            c0[i][j] = 0; c1[i][j] = 0; big[i][j] = 0;
#pragma unroll
            for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
        }
    int nblocks_done = 0;
    // d_b of the finished block times its scale product, for this thread's RM x RN outputs
    auto apply_block = [&](uint32_t b) {
        int32_t sa_lat[RM], sb_lat[RN];
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const uint32_t m = m0 + ty * RM + i;
            sa_lat[i] = m < a.M ? dev::scale_lat(sSA, sSD, a.qs, a.as[dev::sidx(m, b, a.nblk)]) : 0;
        }
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t n = n0 + tx * RN + j;
            sb_lat[j] = n < a.N ? dev::scale_lat(sSA, sSD, a.qs, a.bsc[dev::sidx(n, b, a.nblk)]) : 0;
        }
#pragma unroll
        for (int i = 0; i < RM; ++i)
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                int64_t d = acc[i][j][0];
                if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
                if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
                dev::block_apply<WD>(d, sa_lat[i], sb_lat[j], c0[i][j], c1[i][j], big[i][j]);
#pragma unroll
                for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
            }
        if ((++nblocks_done & 127) == 0) {
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) { big[i][j] += dev::sl128(c1[i][j], 24) + i128(c0[i][j]); c0[i][j] = 0; c1[i][j] = 0; }
        }
    };
    uint32_t wA[8];
    uint4 wB[SB][2];
    auto load_b = [&](uint32_t c) {
#pragma unroll
        for (int s = 0; s < SB; ++s) { wB[s][0] = dev::ldg128(pb + (size_t(c) * SB + s) * 2); wB[s][1] = dev::ldg128(pb + (size_t(c) * SB + s) * 2 + 1); }
    };
    if (cb < ce) {
        if (va) dev::load_group_rt(pa + size_t(cb) * stepA, a.wa, wA);
        if (vb) load_b(cb);
    }
    int buf = 0;
    for (uint32_t c = cb; c < ce; ++c) {
        if (la) {
            uint32_t o[SA][8];
            if (!va) {
#pragma unroll
                for (int i = 0; i < 8; ++i) wA[i] = 0;
            }
            if constexpr (SA == 1) { if (a.wa == 4) dev::decode_mf4_s1(wA, tab4, o); else dev::decode_group_rt<SA>(wA, a.wa, lutA, o); }
            else dev::decode_group_rt<SA>(wA, a.wa, lutA, o);
#pragma unroll
            for (int s = 0; s < SA; ++s)
#pragma unroll
                for (int kw = 0; kw < 8; ++kw) As[buf][s][kw][ra] = int32_t(o[s][kw]);
        }
        if (lb) {
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint4 x = vb ? wB[s][0] : make_uint4(0, 0, 0, 0), y = vb ? wB[s][1] : make_uint4(0, 0, 0, 0);
                Bs[buf][s][0][rb] = int32_t(x.x); Bs[buf][s][1][rb] = int32_t(x.y); Bs[buf][s][2][rb] = int32_t(x.z); Bs[buf][s][3][rb] = int32_t(x.w);
                Bs[buf][s][4][rb] = int32_t(y.x); Bs[buf][s][5][rb] = int32_t(y.y); Bs[buf][s][6][rb] = int32_t(y.z); Bs[buf][s][7][rb] = int32_t(y.w);
            }
        }
        __syncthreads();
        if (c + 1 < ce) {   // next group's global loads overlap the dp4a work below
            if (va) dev::load_group_rt(pa + size_t(c + 1) * stepA, a.wa, wA);
            if (vb) load_b(c + 1);
        }
#pragma unroll
        for (int kw = 0; kw < 8; ++kw) {
            int32_t aw[RM][SA], bw[RN][SB];
#pragma unroll
            for (int s = 0; s < SA; ++s) {
                int32_t v[RM];
                dev::ld_sh<RM>(&As[buf][s][kw][ty * RM], v);
#pragma unroll
                for (int i = 0; i < RM; ++i) aw[i][s] = v[i];
            }
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                int32_t v[RN];
                dev::ld_sh<RN>(&Bs[buf][s][kw][tx * RN], v);
#pragma unroll
                for (int j = 0; j < RN; ++j) bw[j][s] = v[j];
            }
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
#pragma unroll
                    for (int sa = 0; sa < SA; ++sa)
#pragma unroll
                        for (int sb = 0; sb < SB; ++sb)
                            acc[i][j][sa + sb] = dev::dp4a(aw[i][sa], bw[j][sb], acc[i][j][sa + sb]);
        }
        buf ^= 1;
        if ((c + 1) % nbk == 0) apply_block(c / nbk);
    }
    if (cb < ce && ce == nch && nch % nbk) apply_block(nch / nbk);   // partial last block
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t m = m0 + ty * RM + i, n = n0 + tx * RN + j;
            if (m >= a.M || n >= a.N) continue;
            dev::emit(a, blockIdx.z, m, n, big[i][j] + dev::sl128(c1[i][j], 24) + i128(c0[i][j]));
        }
}

// Unblocked dp4a tile kernel, large register tiles. 256 threads = 16 x 16, thread tile RM x RN, chunk of 64
// elements (two groups) so that every thread decodes exactly one A group and copies one decoded B group per
// chunk. Rows / columns of the thread tile are split in runs of 4 (row = (i / 4) * 64 + ty * 4 + i % 4,
// col likewise with tx), so every shared read is one ld.shared.v4 per run of 4 and conflict free; A words
// are broadcast over tx. Inner loop per k word: (RM/4)*SA + (RN/4)*SB vector loads, RM*RN*SA*SB dp4a.
// Tile: TM = 16 * RM rows, TN = 16 * RN columns (RM, RN multiples of 4 or 1).
__host__ __device__ constexpr int tile_row(int i, int ty) { return (i >> 2) * 64 + ty * 4 + (i & 3); }
template <int SA, int SB, int RM, int RN>
__global__ void __launch_bounds__(256, 1) k_gemm64(const KArgs a) {
    constexpr int TM = 16 * RM, TN = 16 * RN, NACC = SA + SB - 1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int32_t (*As)[SA][16][TM] = reinterpret_cast<int32_t (*)[SA][16][TM]>(smem_raw);
    int32_t (*Bs)[SB][16][TN] = reinterpret_cast<int32_t (*)[SB][16][TN]>(smem_raw + size_t(2) * SA * 16 * TM * 4);
    __shared__ unsigned short lutA[256];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    lutA[t] = a.lutA[t];
    dev::Mf4Tab tab4{};
    if (SA == 1 && a.wa == 4) tab4 = dev::mf4_tab(a.qa);
    __syncthreads();
    const uint32_t m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    const uint32_t ng = a.ng, nck = (ng + 1) >> 1;      // chunks of two groups
    const uint32_t cb = blockIdx.z * a.cps, ce = min(nck, cb + a.cps);
    // loader items: A: (row r, group q), 2 * TM items; B: (col c, group q), 2 * TN items
    constexpr int IA = (2 * TM + 255) / 256, IB = (2 * TN + 255) / 256;
    uint32_t wA[IA][8];
    uint4 wB[IB][SB][2];
    auto load = [&](uint32_t c) {
#pragma unroll
        for (int k = 0; k < IA; ++k) {
            const int i = t + 256 * k, r = i % TM, q = i / TM;
            const uint32_t g = 2 * c + q, row = m0 + r;
            if (i < 2 * TM && row < a.M && g < ng) dev::load_group_rt(dev::gptr(a.a, row, g, ng, a.gbA), a.wa, wA[k]);
            else {
#pragma unroll
                for (int j = 0; j < 8; ++j) wA[k][j] = 0;
            }
        }
#pragma unroll
        for (int k = 0; k < IB; ++k) {
            const int i = t + 256 * k, cn = i % TN, q = i / TN;
            const uint32_t g = 2 * c + q, col = n0 + cn;
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                if (i < 2 * TN && col < a.N && g < ng) {
                    const uint4* p = reinterpret_cast<const uint4*>(a.bp) + ((size_t(col) * ng + g) * SB + s) * 2;
                    wB[k][s][0] = dev::ldg128(p); wB[k][s][1] = dev::ldg128(p + 1);
                } else { wB[k][s][0] = make_uint4(0, 0, 0, 0); wB[k][s][1] = make_uint4(0, 0, 0, 0); }
            }
        }
    };
    int32_t acc[RM][RN][NACC];
    int64_t s64[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            s64[i][j] = 0;
#pragma unroll
            for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
        }
    // store the decoded A group(s) and the B words of the chunk held in the raw registers into shared buffer b
    auto stage = [&](int b) {
#pragma unroll
        for (int k = 0; k < IA; ++k) {
            const int i = t + 256 * k;
            if (i < 2 * TM) {
                const int r = i % TM, q = i / TM;
                uint32_t o[SA][8];
                if constexpr (SA == 1) { if (a.wa == 4) dev::decode_mf4_s1(wA[k], tab4, o); else dev::decode_group_rt<SA>(wA[k], a.wa, lutA, o); }
                else dev::decode_group_rt<SA>(wA[k], a.wa, lutA, o);
#pragma unroll
                for (int s = 0; s < SA; ++s)
#pragma unroll
                    for (int j = 0; j < 8; ++j) As[b][s][8 * q + j][r] = int32_t(o[s][j]);
            }
        }
#pragma unroll
        for (int k = 0; k < IB; ++k) {
            const int i = t + 256 * k;
            if (i < 2 * TN) {
                const int cn = i % TN, q = i / TN;
#pragma unroll
                for (int s = 0; s < SB; ++s) {
                    const uint4 x = wB[k][s][0], y = wB[k][s][1];
                    Bs[b][s][8 * q + 0][cn] = int32_t(x.x); Bs[b][s][8 * q + 1][cn] = int32_t(x.y);
                    Bs[b][s][8 * q + 2][cn] = int32_t(x.z); Bs[b][s][8 * q + 3][cn] = int32_t(x.w);
                    Bs[b][s][8 * q + 4][cn] = int32_t(y.x); Bs[b][s][8 * q + 5][cn] = int32_t(y.y);
                    Bs[b][s][8 * q + 6][cn] = int32_t(y.z); Bs[b][s][8 * q + 7][cn] = int32_t(y.w);
                }
            }
        }
    };
    // Software pipeline, one barrier per chunk: iteration c computes from buffer buf while it decodes and
    // stores chunk c + 1 into the other buffer (free: everyone finished reading it before the last barrier)
    // and issues the global loads of chunk c + 2. Decode (ALU / LDS pipes) and dp4a overlap in one basic block.
    if (cb < ce) { load(cb); stage(0); if (cb + 1 < ce) load(cb + 1); __syncthreads(); }
    int buf = 0; uint32_t cnt = 0;
    for (uint32_t c = cb; c < ce; ++c) {
        if (c + 1 < ce) {
            stage(buf ^ 1);
            if (c + 2 < ce) load(c + 2);
        }
#pragma unroll
        for (int kw = 0; kw < 16; ++kw) {
            int32_t aw[RM][SA], bw[RN][SB];
#pragma unroll
            for (int s = 0; s < SA; ++s)
#pragma unroll
                for (int h = 0; h < (RM >= 4 ? RM / 4 : 1); ++h) {
                    int32_t v[RM >= 4 ? 4 : RM];
                    dev::ld_sh<RM >= 4 ? 4 : RM>(&As[buf][s][kw][RM >= 4 ? tile_row(4 * h, ty) : ty], v);
#pragma unroll
                    for (int e = 0; e < (RM >= 4 ? 4 : RM); ++e) aw[4 * h + e][s] = v[e];
                }
#pragma unroll
            for (int s = 0; s < SB; ++s)
#pragma unroll
                for (int h = 0; h < (RN >= 4 ? RN / 4 : 1); ++h) {
                    int32_t v[RN >= 4 ? 4 : RN];
                    dev::ld_sh<RN >= 4 ? 4 : RN>(&Bs[buf][s][kw][RN >= 4 ? tile_row(4 * h, tx) : tx], v);
#pragma unroll
                    for (int e = 0; e < (RN >= 4 ? 4 : RN); ++e) bw[4 * h + e][s] = v[e];
                }
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
#pragma unroll
                    for (int sa = 0; sa < SA; ++sa)
#pragma unroll
                        for (int sb = 0; sb < SB; ++sb)
                            acc[i][j][sa + sb] = dev::dp4a(aw[i][sa], bw[j][sb], acc[i][j][sa + sb]);
        }
        __syncthreads();
        buf ^= 1;
        if (2 * ++cnt >= a.flush) {
            cnt = 0;
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    int64_t d = acc[i][j][0];
                    if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
                    if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
                    s64[i][j] += d;
#pragma unroll
                    for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t m = m0 + (RM >= 4 ? tile_row(i, ty) : ty), n = n0 + (RN >= 4 ? tile_row(j, tx) : tx);
            if (m >= a.M || n >= a.N) continue;
            int64_t d = acc[i][j][0];
            if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
            if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
            dev::emit(a, blockIdx.z, m, n, i128(s64[i][j] + d));
        }
}

// Prepared tiles for the compute-bound kernel. Each operand is decoded once per call to slice words in the
// layout [tile of 64 rows][chunk of 2 groups][slice][16 words k][64 rows]: one (tile, chunk, slice) block is
// 4 KB contiguous and is exactly the shared-memory image of As / Bs (row index fastest), so the main kernel
// only copies it with 128-bit loads / stores.
template <int S>
__global__ void __launch_bounds__(256) k_prep(const KArgs a, int which, uint32_t* out, uint32_t rows128) {
    __shared__ unsigned short lut[256];
    lut[threadIdx.x] = which ? a.lutB[threadIdx.x] : a.lutA[threadIdx.x];
    __syncthreads();
    const uint8_t* data = which ? a.b : a.a;
    const uint32_t rowsP = which ? a.rowsPB : a.rowsPA, gb = which ? a.gbB : a.gbA;
    const int wb = which ? a.wb : a.wa;
    const size_t item = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (item >= size_t(rows128) * 2 * a.nck) return;
    const uint32_t row = uint32_t(item % rows128), g = uint32_t(item / rows128);
    uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0}, o[S][8];
    if (row < rowsP && g < a.ng) dev::load_group_rt(dev::gptr(data, row, g, a.ng, gb), wb, w);
    dev::decode_group_rt<S>(w, wb, lut, o);   // zero codes decode to zero words
    const size_t tile = row >> 6, c = g >> 1;
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int j = 0; j < 8; ++j) out[(((tile * a.nck + c) * S + s) * 16 + 8 * (g & 1) + j) * 64 + (row & 63)] = o[s][j];
}

// Compute-bound dp4a kernel on prepared tiles. Same thread / register tiling as k_gemm64 (see there); the
// staging is a pure copy: per chunk each thread moves TM/64*SA + TN/64*SB uint4 from global to shared.
// Pipeline as in k_gemm64: iteration c computes from buffer buf, stores chunk c + 1 into the other buffer and
// issues the global loads of chunk c + 2; one barrier per chunk.
template <int SA, int SB, int RM, int RN>
__global__ void __launch_bounds__(256, 2) k_gemm_pp(const KArgs a) {
    constexpr int TM = 16 * RM, TN = 16 * RN, NACC = SA + SB - 1, UA = TM / 64 * SA, UB = TN / 64 * SB;
    static_assert(TM % 64 == 0 && TN % 64 == 0, "prepared tiles are 64 rows");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int32_t (*As)[SA][16][TM] = reinterpret_cast<int32_t (*)[SA][16][TM]>(smem_raw);
    int32_t (*Bs)[SB][16][TN] = reinterpret_cast<int32_t (*)[SB][16][TN]>(smem_raw + size_t(2) * SA * 16 * TM * 4);
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const uint32_t m0 = blockIdx.y * TM, n0 = blockIdx.x * TN, nck = a.nck;
    const uint32_t cb = blockIdx.z * a.cps, ce = min(nck, cb + a.cps);
    const int kw = t >> 4, c4 = (t & 15) * 4;          // this thread's uint4 inside a 4 KB block
    uint4 ra[UA], rb[UB];
    auto load = [&](uint32_t c) {
#pragma unroll
        for (int u = 0; u < TM / 64; ++u)
#pragma unroll
            for (int s = 0; s < SA; ++s)
                ra[u * SA + s] = dev::ldg128(a.ap + ((size_t(m0 / 64 + u) * nck + c) * SA + s) * 1024 + t * 4);
#pragma unroll
        for (int u = 0; u < TN / 64; ++u)
#pragma unroll
            for (int s = 0; s < SB; ++s)
                rb[u * SB + s] = dev::ldg128(a.bq + ((size_t(n0 / 64 + u) * nck + c) * SB + s) * 1024 + t * 4);
    };
    auto stage = [&](int b) {
#pragma unroll
        for (int u = 0; u < TM / 64; ++u)
#pragma unroll
            for (int s = 0; s < SA; ++s) *reinterpret_cast<uint4*>(&As[b][s][kw][64 * u + c4]) = ra[u * SA + s];
#pragma unroll
        for (int u = 0; u < TN / 64; ++u)
#pragma unroll
            for (int s = 0; s < SB; ++s) *reinterpret_cast<uint4*>(&Bs[b][s][kw][64 * u + c4]) = rb[u * SB + s];
    };
    int32_t acc[RM][RN][NACC];
    int64_t s64[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            s64[i][j] = 0;
#pragma unroll
            for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
        }
    if (cb < ce) { load(cb); stage(0); if (cb + 1 < ce) load(cb + 1); __syncthreads(); }
    int buf = 0; uint32_t cnt = 0;
    for (uint32_t c = cb; c < ce; ++c) {
        if (c + 1 < ce) {
            stage(buf ^ 1);
            if (c + 2 < ce) load(c + 2);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t aw[RM][SA], bw[RN][SB];
#pragma unroll
            for (int s = 0; s < SA; ++s)
#pragma unroll
                for (int h = 0; h < RM / 4; ++h) {
                    int32_t v[4];
                    dev::ld_sh<4>(&As[buf][s][k][tile_row(4 * h, ty)], v);
#pragma unroll
                    for (int e = 0; e < 4; ++e) aw[4 * h + e][s] = v[e];
                }
#pragma unroll
            for (int s = 0; s < SB; ++s)
#pragma unroll
                for (int h = 0; h < RN / 4; ++h) {
                    int32_t v[4];
                    dev::ld_sh<4>(&Bs[buf][s][k][tile_row(4 * h, tx)], v);
#pragma unroll
                    for (int e = 0; e < 4; ++e) bw[4 * h + e][s] = v[e];
                }
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
#pragma unroll
                    for (int sa = 0; sa < SA; ++sa)
#pragma unroll
                        for (int sb = 0; sb < SB; ++sb)
                            acc[i][j][sa + sb] = dev::dp4a(aw[i][sa], bw[j][sb], acc[i][j][sa + sb]);
        }
        __syncthreads();
        buf ^= 1;
        if (2 * ++cnt >= a.flush) {
            cnt = 0;
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    int64_t d = acc[i][j][0];
                    if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
                    if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
                    s64[i][j] += d;
#pragma unroll
                    for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t m = m0 + tile_row(i, ty), n = n0 + tile_row(j, tx);
            if (m >= a.M || n >= a.N) continue;
            int64_t d = acc[i][j][0];
            if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
            if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
            dev::emit(a, blockIdx.z, m, n, i128(s64[i][j] + d));
        }
}

// Block scale lattice ints (signed) in layout [block][row padded to 128]; zero for padded rows.
__global__ void __launch_bounds__(256) k_prep_scales(const KArgs a, int which, int32_t* out, uint32_t rows128) {
    __shared__ int32_t tA[32], tD[32];
    if (threadIdx.x < 32) { tA[threadIdx.x] = a.qs.A[threadIdx.x]; tD[threadIdx.x] = a.qs.D[threadIdx.x]; }
    __syncthreads();
    const size_t item = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (item >= size_t(rows128) * a.nblk) return;
    const uint32_t row = uint32_t(item % rows128), b = uint32_t(item / rows128);
    const uint32_t rowsP = which ? a.rowsPB : a.rowsPA;
    const uint16_t* bs = which ? a.bsc : a.as;
    out[size_t(b) * rows128 + row] = row < rowsP ? dev::scale_lat(tA, tD, a.qs, bs[dev::sidx(row, b, a.nblk)]) : 0;
}

// Blocked variant of k_gemm_pp (blocks of nb = block / 32 groups, any nb; d_b fits int32, see wide_d).
// After every finished block the int32 slice sums become d_b and are added exactly as d_b * (Isa * Isb):
// P = Isa * Isb = ph * 2^24 + pl, two mad.wide per output into limbs c0 (weight 1) and c1 (weight 2^24);
// every 128 blocks the limbs are normalised into a third limb c2 (weight 2^48). The scale lattice ints of
// the thread's rows / columns come from prepared int32 arrays with one 128-bit load per run of 4.
// Split-K chunk ranges are multiples of the block, so blocks never straddle splits.
template <int SA, int SB, int RM, int RN>
__global__ void __launch_bounds__(256, 1) k_gemm_ppb(const KArgs a) {
    constexpr int TM = 16 * RM, TN = 16 * RN, NACC = SA + SB - 1, UA = TM / 64 * SA, UB = TN / 64 * SB;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int32_t (*As)[SA][16][TM] = reinterpret_cast<int32_t (*)[SA][16][TM]>(smem_raw);
    int32_t (*Bs)[SB][16][TN] = reinterpret_cast<int32_t (*)[SB][16][TN]>(smem_raw + size_t(2) * SA * 16 * TM * 4);
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const uint32_t m0 = blockIdx.y * TM, n0 = blockIdx.x * TN, nck = a.nck, nb = a.block >> 5, ng = a.ng;
    const uint32_t cb = blockIdx.z * a.cps, ce = min(nck, cb + a.cps);
    const int kw = t >> 4, c4 = (t & 15) * 4;
    uint4 ra[UA], rb[UB];
    auto load = [&](uint32_t c) {
#pragma unroll
        for (int u = 0; u < TM / 64; ++u)
#pragma unroll
            for (int s = 0; s < SA; ++s)
                ra[u * SA + s] = dev::ldg128(a.ap + ((size_t(m0 / 64 + u) * nck + c) * SA + s) * 1024 + t * 4);
#pragma unroll
        for (int u = 0; u < TN / 64; ++u)
#pragma unroll
            for (int s = 0; s < SB; ++s)
                rb[u * SB + s] = dev::ldg128(a.bq + ((size_t(n0 / 64 + u) * nck + c) * SB + s) * 1024 + t * 4);
    };
    auto stage = [&](int b) {
#pragma unroll
        for (int u = 0; u < TM / 64; ++u)
#pragma unroll
            for (int s = 0; s < SA; ++s) *reinterpret_cast<uint4*>(&As[b][s][kw][64 * u + c4]) = ra[u * SA + s];
#pragma unroll
        for (int u = 0; u < TN / 64; ++u)
#pragma unroll
            for (int s = 0; s < SB; ++s) *reinterpret_cast<uint4*>(&Bs[b][s][kw][64 * u + c4]) = rb[u * SB + s];
    };
    int32_t acc[RM][RN][NACC];
    int64_t c0[RM][RN], c1[RM][RN], c2[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            c0[i][j] = 0; c1[i][j] = 0; c2[i][j] = 0;
#pragma unroll
            for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
        }
    uint32_t gcnt = 0, bidx = (2 * cb) / nb, nfold = 0;
    auto apply = [&]() {
        int32_t sa[RM], sb[RN];
#pragma unroll
        for (int h = 0; h < RM / 4; ++h) {
            int32_t v[4];
            dev::ld_sh<4>(a.sal + size_t(bidx) * a.rows128A + m0 + tile_row(4 * h, ty), v);   // global, 16 B aligned
#pragma unroll
            for (int e = 0; e < 4; ++e) sa[4 * h + e] = v[e];
        }
#pragma unroll
        for (int h = 0; h < RN / 4; ++h) {
            int32_t v[4];
            dev::ld_sh<4>(a.sbl + size_t(bidx) * a.rows128B + n0 + tile_row(4 * h, tx), v);
#pragma unroll
            for (int e = 0; e < 4; ++e) sb[4 * h + e] = v[e];
        }
#pragma unroll
        for (int i = 0; i < RM; ++i)
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                int64_t d = acc[i][j][0];
                if (NACC > 1) d += dev::sl64(acc[i][j][1], 7);
                if (NACC > 2) d += dev::sl64(acc[i][j][2], 14);
                const uint32_t lo = uint32_t(sa[i]) * uint32_t(sb[j]);          // the low 32 bits of the signed product
                const int hi = __mulhi(sa[i], sb[j]);
                const int pl = int(lo & 0xFFFFFFu), ph = int((uint32_t(hi) << 8) | (lo >> 24));
                c0[i][j] = dev::madw(int(d), pl, c0[i][j]);
                c1[i][j] = dev::madw(int(d), ph, c1[i][j]);
#pragma unroll
                for (int q = 0; q < NACC; ++q) acc[i][j][q] = 0;
            }
        ++bidx; gcnt = 0;
        if ((++nfold & 127) == 0) {
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    c1[i][j] += c0[i][j] >> 24; c0[i][j] &= 0xFFFFFF;
                    c2[i][j] += c1[i][j] >> 24; c1[i][j] &= 0xFFFFFF;
                }
        }
    };
    if (cb < ce) { load(cb); stage(0); if (cb + 1 < ce) load(cb + 1); __syncthreads(); }
    int buf = 0;
    for (uint32_t c = cb; c < ce; ++c) {
        if (c + 1 < ce) {
            stage(buf ^ 1);
            if (c + 2 < ce) load(c + 2);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int k = 8 * half; k < 8 * half + 8; ++k) {
                int32_t aw[RM][SA], bw[RN][SB];
#pragma unroll
                for (int s = 0; s < SA; ++s)
#pragma unroll
                    for (int h = 0; h < RM / 4; ++h) {
                        int32_t v[4];
                        dev::ld_sh<4>(&As[buf][s][k][tile_row(4 * h, ty)], v);
#pragma unroll
                        for (int e = 0; e < 4; ++e) aw[4 * h + e][s] = v[e];
                    }
#pragma unroll
                for (int s = 0; s < SB; ++s)
#pragma unroll
                    for (int h = 0; h < RN / 4; ++h) {
                        int32_t v[4];
                        dev::ld_sh<4>(&Bs[buf][s][k][tile_row(4 * h, tx)], v);
#pragma unroll
                        for (int e = 0; e < 4; ++e) bw[4 * h + e][s] = v[e];
                    }
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RN; ++j)
#pragma unroll
                        for (int sa = 0; sa < SA; ++sa)
#pragma unroll
                            for (int sb = 0; sb < SB; ++sb)
                                acc[i][j][sa + sb] = dev::dp4a(aw[i][sa], bw[j][sb], acc[i][j][sa + sb]);
            }
            const uint32_t gidx = 2 * c + half;           // group just finished
            if (gidx < ng && (++gcnt == nb || gidx + 1 == ng)) apply();
        }
        __syncthreads();
        buf ^= 1;
    }
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t m = m0 + tile_row(i, ty), n = n0 + tile_row(j, tx);
            if (m >= a.M || n >= a.N) continue;
            dev::emit(a, blockIdx.z, m, n, dev::sl128(c2[i][j], 48) + dev::sl128(c1[i][j], 24) + i128(c0[i][j]));
        }
}

// MF16 (or any pair with a 16-bit operand): lattice integers up to 2^17 in shared memory, products
// 32 x 32 -> 64 with mad.wide. Per-chunk sums (32 products < 2^53) are folded into int128 every 512 chunks,
// block sums (block <= 16384, < 2^62) are exact in int64 and multiplied by the scale product in int128.
template <bool BL, int RM, int RN>
__global__ void __launch_bounds__(256) k_gemm_wide(const KArgs a) {
    constexpr int TM = 16 * RM, TN = 16 * RN;
    __shared__ int32_t As[2][32][TM], Bs[2][32][TN];
    __shared__ int32_t tAa[32], tDa[32], tAb[32], tDb[32], tAs[32], tDs[32];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    if (t < 32) {
        tAa[t] = a.qa.A[t]; tDa[t] = a.qa.D[t]; tAb[t] = a.qb.A[t]; tDb[t] = a.qb.D[t]; tAs[t] = a.qs.A[t]; tDs[t] = a.qs.D[t];
    }
    __syncthreads();
    const uint32_t m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    const uint32_t nch = a.Kp >> 5, nbk = BL ? (a.block >> 5) : 1;
    const uint32_t cb = blockIdx.z * a.cps, ce = min(nch, cb + a.cps);
    int64_t acc[RM][RN];
    i128 big[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) { acc[i][j] = 0; big[i][j] = 0; }
    auto apply_block = [&](uint32_t b) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const uint32_t m = m0 + ty + 16 * i;
            const int sa = m < a.M ? dev::scale_lat(tAs, tDs, a.qs, a.as[dev::sidx(m, b, a.nblk)]) : 0;
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const uint32_t n = n0 + tx + 16 * j;
                const int sb = n < a.N ? dev::scale_lat(tAs, tDs, a.qs, a.bsc[dev::sidx(n, b, a.nblk)]) : 0;
                big[i][j] += i128(acc[i][j]) * dev::mulw(sa, sb);
                acc[i][j] = 0;
            }
        }
    };
    int buf = 0; uint32_t cnt = 0;
    const uint32_t sga = a.qa.sign, sgb = a.qb.sign;
    for (uint32_t c = cb; c < ce; ++c) {
        // 8 elements per loader item: A rows (t < TM*4: row t % TM, quarter t / TM), B likewise
        if (t < TM * 4) {
            const int r = t % TM, q = t / TM; const uint32_t m = m0 + r;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                As[buf][8 * q + i][r] = m < a.M ? dev::dec_sh(tAa, tDa, a.qa.logR, sga, dev::elem_code(a.a, m, c * 32 + 8 * q + i, a.wa, a.ng, a.gbA)) : 0;
        }
        if (t < TN * 4) {
            const int r = t % TN, q = t / TN; const uint32_t n = n0 + r;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                Bs[buf][8 * q + i][r] = n < a.N ? dev::dec_sh(tAb, tDb, a.qb.logR, sgb, dev::elem_code(a.b, n, c * 32 + 8 * q + i, a.wb, a.ng, a.gbB)) : 0;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            int32_t aw[RM], bw[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i) aw[i] = As[buf][k][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < RN; ++j) bw[j] = Bs[buf][k][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) acc[i][j] = dev::madw(aw[i], bw[j], acc[i][j]);
        }
        buf ^= 1;
        if (BL) {
            if ((c + 1) % nbk == 0) apply_block(c / nbk);
        } else if (++cnt >= 512) {
            cnt = 0;
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) { big[i][j] += acc[i][j]; acc[i][j] = 0; }
        }
    }
    if (BL && cb < ce && ce == nch && nch % nbk) apply_block(nch / nbk);
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const uint32_t m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (m < a.M && n < a.N) dev::emit(a, blockIdx.z, m, n, big[i][j] + (BL ? i128(0) : i128(acc[i][j])));
        }
}

namespace detail {
// K splits so that grid.x * grid.y * nsplit >= 4 blocks per SM, each split >= 16 chunks (512 elements).
inline void plan_split(KArgs& a, size_t blocks, size_t nbk, int& nsplit) {
    const size_t nch = a.Kp >> 5, outs = size_t(a.M) * a.N;
    size_t want = (4 * size_t(sm_count()) + blocks - 1) / blocks;
    size_t maxs = std::max<size_t>(1, nch / 16);
    size_t ns = std::max<size_t>(1, std::min(want, maxs));
    size_t cps = (nch + ns - 1) / ns;
    cps = (cps + nbk - 1) / nbk * nbk;
    ns = (nch + cps - 1) / cps;
    if (ns * outs * 16 > kMaxWorkspace) { ns = 1; cps = nch; }
    a.cps = uint32_t(cps); nsplit = int(ns);
    a.ws = ns > 1 ? workspace(ns * outs * 16) : nullptr;
}
template <class Kern>
inline void launch_tile(KArgs a, Kern kern, int tm, int tn, cudaStream_t st) {
    const size_t gx = (a.N + tn - 1) / tn, gy = (a.M + tm - 1) / tm;
    int nsplit = 1;
    plan_split(a, gx * gy, a.block ? a.block / 32 : 1, nsplit);
    dim3 grid{unsigned(gx), unsigned(gy), unsigned(nsplit)};
    kern<<<grid, 256, 0, st>>>(a);
    MF_CUDA_CHECK(cudaGetLastError());
    if (nsplit > 1) {
        const size_t outs = size_t(a.M) * a.N;
        k_reduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, nsplit);
        MF_CUDA_CHECK(cudaGetLastError());
    }
}
template <int SB>
inline void prep_b(KArgs& a, cudaStream_t st) {
    const size_t ng = a.Kp >> 5, items = size_t(a.N) * ng;
    a.bp = prep_buffer(items * SB * 32);
    k_prep_b<SB><<<unsigned((items + 255) / 256), 256, 0, st>>>(a, const_cast<uint32_t*>(a.bp));
    MF_CUDA_CHECK(cudaGetLastError());
}
// k_gemm64 launch: dynamic shared memory for the double-buffered slice tiles, chunks are pairs of groups.
template <int SA, int SB, int RM, int RN>
inline void launch_tile64(KArgs a, cudaStream_t st) {
    constexpr int TM = 16 * RM, TN = 16 * RN;
    const size_t smem = size_t(2) * 16 * 4 * (size_t(SA) * TM + size_t(SB) * TN);
    auto kern = k_gemm64<SA, SB, RM, RN>;
    MF_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const size_t gx = (a.N + TN - 1) / TN, gy = (a.M + TM - 1) / TM;
    const size_t nck = (size_t(a.ng) + 1) / 2, outs = size_t(a.M) * a.N;
    size_t want = (4 * size_t(sm_count()) + gx * gy - 1) / (gx * gy);
    size_t ns = std::max<size_t>(1, std::min(want, std::max<size_t>(1, nck / 8)));
    size_t cps = (nck + ns - 1) / ns;
    ns = (nck + cps - 1) / cps;
    if (ns * outs * 16 > kMaxWorkspace) { ns = 1; cps = nck; }
    a.cps = uint32_t(cps);
    a.ws = ns > 1 ? workspace(ns * outs * 16) : nullptr;
    dim3 grid{unsigned(gx), unsigned(gy), unsigned(ns)};
    kern<<<grid, 256, smem, st>>>(a);
    MF_CUDA_CHECK(cudaGetLastError());
    if (ns > 1) { k_reduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, int(ns)); MF_CUDA_CHECK(cudaGetLastError()); }
}
template <int SA, int SB>
inline void run_tile64(const KArgs& a, cudaStream_t st) {
    if constexpr (SA == 1 && SB == 1) { if (a.N <= 64) launch_tile64<1, 1, 8, 4>(a, st); else launch_tile64<1, 1, 8, 8>(a, st); }
    else if constexpr (SA == 1) { if (a.N <= 32) launch_tile64<1, 2, 8, 1>(a, st); else launch_tile64<1, 2, 8, 4>(a, st); }
    else if constexpr (SB == 1) { if (a.N <= 64) launch_tile64<2, 1, 4, 4>(a, st); else launch_tile64<2, 1, 4, 8>(a, st); }
    else { if (a.N <= 32) launch_tile64<2, 2, 4, 1>(a, st); else launch_tile64<2, 2, 4, 4>(a, st); }
}
// Prepared-tile launch: k_prep for A and B, then k_gemm_pp (tile TM x TN, K split as in launch_tile64).
template <int SA, int SB, int RM, int RN>
inline void launch_pp(KArgs a, cudaStream_t st) {
    constexpr int TM = 16 * RM, TN = 16 * RN;
    const size_t rowsA = (size_t(a.M) + 127) / 128 * 128, rowsB = (size_t(a.N) + 127) / 128 * 128;
    const size_t nck = (size_t(a.ng) + 1) / 2;
    const size_t wordsA = rowsA / 64 * nck * SA * 1024, wordsB = rowsB / 64 * nck * SB * 1024;
    uint32_t* buf = prep_buffer((wordsA + wordsB) * 4);
    a.nck = uint32_t(nck); a.ap = buf; a.bq = buf + wordsA;
    k_prep<SA><<<unsigned((rowsA * 2 * nck + 255) / 256), 256, 0, st>>>(a, 0, buf, uint32_t(rowsA));
    k_prep<SB><<<unsigned((rowsB * 2 * nck + 255) / 256), 256, 0, st>>>(a, 1, buf + wordsA, uint32_t(rowsB));
    MF_CUDA_CHECK(cudaGetLastError());
    const size_t smem = size_t(2) * 16 * 4 * (size_t(SA) * TM + size_t(SB) * TN);
    auto kern = k_gemm_pp<SA, SB, RM, RN>;
    MF_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const size_t gx = (a.N + TN - 1) / TN, gy = (a.M + TM - 1) / TM, outs = size_t(a.M) * a.N;
    size_t want = (4 * size_t(sm_count()) + gx * gy - 1) / (gx * gy);
    size_t ns = std::max<size_t>(1, std::min(want, std::max<size_t>(1, nck / 8)));
    size_t cps = (nck + ns - 1) / ns;
    ns = (nck + cps - 1) / cps;
    if (ns * outs * 16 > kMaxWorkspace) { ns = 1; cps = nck; }
    a.cps = uint32_t(cps);
    a.ws = ns > 1 ? workspace(ns * outs * 16) : nullptr;
    dim3 grid{unsigned(gx), unsigned(gy), unsigned(ns)};
    kern<<<grid, 256, smem, st>>>(a);
    MF_CUDA_CHECK(cudaGetLastError());
    if (ns > 1) { k_reduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, int(ns)); MF_CUDA_CHECK(cudaGetLastError()); }
}
// Tile per slice structure: 128 registers cap, 2 CTAs per SM (chosen by measurement on a Tesla P4).
template <int SA, int SB>
inline void run_pp(const KArgs& a, cudaStream_t st) {
    if constexpr (SA == 1 && SB == 1) launch_pp<1, 1, 8, 4>(a, st);
    else if constexpr (SA == 1) launch_pp<1, 2, 8, 4>(a, st);
    else if constexpr (SB == 1) launch_pp<2, 1, 4, 8>(a, st);
    else launch_pp<2, 2, 4, 4>(a, st);
}
// Blocked prepared-tile launch (4 x 4 register tile): tiles as launch_pp plus the scale lattice arrays.
template <int SA, int SB>
inline void launch_ppb(KArgs a, cudaStream_t st) {
    constexpr int RM = 4, RN = 4, TM = 64, TN = 64;
    const size_t rowsA = (size_t(a.M) + 127) / 128 * 128, rowsB = (size_t(a.N) + 127) / 128 * 128;
    const size_t nck = (size_t(a.ng) + 1) / 2;
    const size_t wordsA = rowsA / 64 * nck * SA * 1024, wordsB = rowsB / 64 * nck * SB * 1024;
    const size_t slA = rowsA * a.nblk, slB = rowsB * a.nblk;
    uint32_t* buf = prep_buffer((wordsA + wordsB + slA + slB) * 4);
    a.nck = uint32_t(nck); a.ap = buf; a.bq = buf + wordsA;
    int32_t* sl = reinterpret_cast<int32_t*>(buf + wordsA + wordsB);
    a.sal = sl; a.sbl = sl + slA; a.rows128A = uint32_t(rowsA); a.rows128B = uint32_t(rowsB);
    k_prep<SA><<<unsigned((rowsA * 2 * nck + 255) / 256), 256, 0, st>>>(a, 0, buf, uint32_t(rowsA));
    k_prep<SB><<<unsigned((rowsB * 2 * nck + 255) / 256), 256, 0, st>>>(a, 1, buf + wordsA, uint32_t(rowsB));
    k_prep_scales<<<unsigned((slA + 255) / 256), 256, 0, st>>>(a, 0, const_cast<int32_t*>(a.sal), uint32_t(rowsA));
    k_prep_scales<<<unsigned((slB + 255) / 256), 256, 0, st>>>(a, 1, const_cast<int32_t*>(a.sbl), uint32_t(rowsB));
    MF_CUDA_CHECK(cudaGetLastError());
    const size_t smem = size_t(2) * 16 * 4 * (size_t(SA) * TM + size_t(SB) * TN);
    auto kern = k_gemm_ppb<SA, SB, RM, RN>;
    MF_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const size_t gx = (a.N + TN - 1) / TN, gy = (a.M + TM - 1) / TM, outs = size_t(a.M) * a.N;
    const size_t nb = a.block / 32, unit = nb % 2 ? nb : nb / 2;   // chunks per block-aligned unit: 2 * unit % nb == 0
    size_t want = (4 * size_t(sm_count()) + gx * gy - 1) / (gx * gy);
    size_t ns = std::max<size_t>(1, std::min(want, std::max<size_t>(1, nck / (8 * unit))));
    size_t cps = (nck + ns - 1) / ns;
    cps = (cps + unit - 1) / unit * unit;
    ns = (nck + cps - 1) / cps;
    if (ns * outs * 16 > kMaxWorkspace) { ns = 1; cps = nck; }
    a.cps = uint32_t(cps);
    a.ws = ns > 1 ? workspace(ns * outs * 16) : nullptr;
    dim3 grid{unsigned(gx), unsigned(gy), unsigned(ns)};
    kern<<<grid, 256, smem, st>>>(a);
    MF_CUDA_CHECK(cudaGetLastError());
    if (ns > 1) { k_reduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, int(ns)); MF_CUDA_CHECK(cudaGetLastError()); }
}
template <int SA, int SB, bool BL, bool WD>
inline void run_tile_cfg(KArgs a, cudaStream_t st) {
    if constexpr (!BL) { if (a.N >= 64) { run_pp<SA, SB>(a, st); return; } }
    if constexpr (BL && !WD) { if (a.N >= 64) { launch_ppb<SA, SB>(a, st); return; } }
    prep_b<SB>(a, st);
    if constexpr (!BL) { run_tile64<SA, SB>(a, st); return; }
    if (a.N <= 32) launch_tile(a, k_gemm<SA, SB, WD, 2, 1>, 32, 16, st);
    else launch_tile(a, k_gemm<SA, SB, WD, 2, 2>, 32, 32, st);
}
template <bool BL, bool WD>
inline void run_tile_slices(const KArgs& a, const DeviceTensor& A, const DeviceTensor& B, cudaStream_t st) {
    const int sa = slices_of(A.format), sb = slices_of(B.format);
    if (sa == 1 && sb == 1) run_tile_cfg<1, 1, BL, WD>(a, st);
    else if (sa == 1) run_tile_cfg<1, 2, BL, WD>(a, st);
    else if (sb == 1) run_tile_cfg<2, 1, BL, WD>(a, st);
    else run_tile_cfg<2, 2, BL, WD>(a, st);
}
template <bool BL>
inline void run_wide(const KArgs& a, cudaStream_t st) {
    if (a.N <= 32) launch_tile(a, k_gemm_wide<BL, 4, 1>, 64, 16, st);
    else launch_tile(a, k_gemm_wide<BL, 2, 2>, 32, 32, st);
}
} // detail

// ---------------------------------------------------------------- public interface
// Path choice: K = 0 trivial, N <= 8 narrow GEMV kernel, other narrow shapes the dp4a tile kernel,
// any MF16 operand the int64 tile kernel.
inline void gemm_out(const DeviceTensor& A, const DeviceTensor& B, const OutSpec& out, cudaStream_t st = 0) {
    KArgs a = detail::make_args(A, B, out);
    if (A.rows == 0 || B.rows == 0) return;
    if (!A.cols) { detail::launch_empty(a, st); return; }
    if (detail::launch_gemv_nv(a, A, B, st)) return;
    if (detail::narrow_ok(A, B)) {
        if (!A.block) detail::run_tile_slices<false, false>(a, A, B, st);
        else if (detail::wide_d(A, B)) detail::run_tile_slices<true, true>(a, A, B, st);
        else detail::run_tile_slices<true, false>(a, A, B, st);
        return;
    }
    if (A.block) detail::run_wide<true>(a, st); else detail::run_wide<false>(a, st);
}
inline void gemv_out(const DeviceTensor& A, const DeviceTensor& X, const OutSpec& out, cudaStream_t st = 0) {
    gemm_out(A, X, out, st);
}
inline Tensor gemm(const DeviceTensor& A, const DeviceTensor& B, Format dst = Format::Same, int scale = 0,
                   cudaStream_t st = 0) {
    if (dst == Format::Same) dst = A.format;
    return detail::run_to_tensor(A.rows, B.rows, dst, scale, st, [&](const OutSpec& o) { gemm_out(A, B, o, st); });
}
inline Tensor gemv(const DeviceTensor& A, const DeviceTensor& X, Format dst = Format::Same, int scale = 0,
                   cudaStream_t st = 0) {
    return gemm(A, X, dst, scale, st);
}
inline std::vector<uint32_t> gemm_float(const DeviceTensor& A, const DeviceTensor& B, Source to,
                                        unsigned* flags = nullptr, cudaStream_t st = 0) {
    return detail::run_to_float(A.rows * B.rows, to, st, [&](const OutSpec& o) { gemm_out(A, B, o, st); }, flags);
}
#endif // __CUDACC__
} } // mf::cuda
#endif // MF_GEMM_CUH
