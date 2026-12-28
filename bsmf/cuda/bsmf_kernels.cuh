// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// BSMF | CUDA kernels (device code). Included only by bsmf_inst.cu, which instantiates one kernel family per translation unit.
// One warp per R rows of the weight tensor A for N <= 8 activation rows (GEMV); tiled shared-memory kernels for any N (GEMM). Weights are decoded in registers by
// byte permutes (MF4, MF6); the activations are two int8 planes (K = x0 + 2 x1), so a block sum is d = d0 + 2 d1 from two dp4a chains; the block sum is weighted by
// the relative code T of the weights. The activation block J of 32 elements has the scale byte mu 2^x (MF8-A; static MF8 is the byte 0): the weighted sum S of the
// weight blocks inside J is multiplied by mu and shifted by x into an int64 accumulator, the row scale Q is applied once, and the exact result acc Q is rounded
// once to an MF16 code (round_mf16). Results are bit-identical to bsmf::gemm_ref.
// MF16-A output (Args::out_scale, codes Y[n][m]): the 32 outputs of a scale block (consecutive rows of one column) are rounded with the block scale found inside the kernel, from the
// accumulators in registers: the scale byte c needed by an output is monotone in |acc Q|, so the byte of the block is the maximum of the bytes of its outputs (register maxima, a
// shuffle, and a shared-memory atomic maximum over the warps that hold the block); then the 32 codes are rounded with it and stored. A CTA covers whole blocks of 32 rows; nothing is
// written but the codes and the scale bytes (and, on request, the exact values). The GEMV kernel takes 4 warps per CTA and runs G = 32 / (4 R) groups of rows per warp one after the other.
//
// Bounds (|K_x| <= 182, T <= 256, T mu <= 3840, |K_w| <= 8 for MF4, 42 for MF6, mu <= 15, x <= 15): the only int32 sums are those inside one block J of 32 elements. S < 32 * 8 * 182 * 256
// = 1.19e7 (MF4) or 32 * 42 * 182 * 256 = 6.26e7 (MF6), S mu < 1.8e8 / 9.4e8 < 2^31; the int64 accumulators hold K / 32 * 2^19 * 6.3e7 < 2^58 for rows up to 65536.
// The sum of every block J is added to a double word (hi, lo) of two 32-bit registers right after it is complete, so no widening interval is needed: t = S mu (or, for blocks
// of 32 weights, S computed with the weights T mu <= 3840, which is the same integer), then lo += t << x with the carry into hi += (t sign-extended) >> (32 - x).
// The double word holds the sum exactly (< 2^58); the 64-bit value is formed once per output.
// MF16-A bounds (epilogue only): |acc| < 2^58, Q <= 753656 < 2^20, |mt| < 2^24, so the magnitude P = |acc| Q |mt| < 2^102 is a 128-bit integer; mf16a_need leaves with byte 127 unless
// P 2^(E + 3) < 2^35 and then works on a 64-bit ceiling; round_mf16_div shifts the 128-bit value down to a quotient argument below 2^21 (larger values saturate) before the 32-bit division by mu.
#ifndef BSMF_KERNELS_CUH
#define BSMF_KERNELS_CUH
#include "bsmf.cuh"

namespace bsmf { namespace cuda {

// The decoders below hold the profile U constants as literals: m0 = 6 (MF4), 20 (MF6), and the nodes K = 0 .. 6, 8 of MF4.
static_assert(element_k(4, 6) == 6 && element_k(4, 7) == 8 && element_k(6, 20) == 20 && element_k(6, 21) == 22 && 0x6C6C6C6Cu == 0x01010101u * (128 - 20), "decoder constants");
__device__ __forceinline__ int dp4a(uint32_t a, uint32_t b, int c) {
    int r; asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}

// Eight MF4 codes of a 32-bit word (low nibble first) -> two words of four signed int8 lattice integers (K = 0 1 2 3 4 5 6 8, sign in bit 3).
// The magnitudes and their negatives come from byte permutes (the nibbles are the selectors), the sign masks from permutes in sign-replicate mode.
__device__ __forceinline__ uint32_t bsel(uint32_t a, uint32_t b, uint32_t m) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(m), "r"(b), "r"(a)); return r; }   // m ? b : a
// prmt in its native form: a selector nibble with the top bit set replicates the sign bit of the selected byte (the intrinsic masks it off).
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
__device__ __forceinline__ void decode4(uint32_t v, uint32_t& w0, uint32_t& w1) {
    const uint32_t mlo = v & 0x7777u, mhi = (v >> 16) & 0x7777u, v4 = v << 4;
    const uint32_t slo = prmt(v4, v, 0xD9C8u), shi = prmt(v4, v, 0xFBEAu);
    w0 = bsel(__byte_perm(0x03020100u, 0x08060504u, mlo), __byte_perm(0xFDFEFF00u, 0xF8FAFBFCu, mlo), slo);
    w1 = bsel(__byte_perm(0x03020100u, 0x08060504u, mhi), __byte_perm(0xFDFEFF00u, 0xF8FAFBFCu, mhi), shi);
}

// 32 MF4 elements = 128 bits (uint4) -> eight int8x4 words
__device__ __forceinline__ void decode32_w4(const uint4& u, uint32_t (&o)[8]) {
    decode4(u.x, o[0], o[1]); decode4(u.y, o[2], o[3]); decode4(u.z, o[4], o[5]); decode4(u.w, o[6], o[7]);
}
// Four MF6 codes (3 bytes of two consecutive words, starting at byte OFF) -> four signed int8 lattice integers (K = m + max(0, m - 20), sign in bit 5).
template <int OFF>
__device__ __forceinline__ uint32_t decode6(uint32_t lo, uint32_t hi) {
    constexpr uint32_t sel = OFF == 0 ? 0x2110u : OFF == 1 ? 0x3221u : OFF == 2 ? 0x4332u : 0x5443u;     // bytes b0 b1 b1 b2
    const uint32_t x = __byte_perm(lo, hi, sel);
    uint32_t r = bsel(x, x << 2, 0x3F00u);
    r = bsel(r, x >> 4, 0x3F0000u); r = bsel(r, x >> 2, 0x3F000000u);
    r &= 0x3F3F3F3Fu;                                                  // the four codes, one per byte
    const uint32_t m = r & 0x1F1F1F1Fu, q = m + 0x6C6C6C6Cu;
    const uint32_t k = m + (q & prmt(q, 0, 0xBA98u) & 0x7F7F7F7Fu);
    const uint32_t neg = k & prmt(r << 2, 0, 0xBA98u);
    return ((k | 0x80808080u) - (neg << 1)) ^ 0x80808080u;
}
// 32 MF6 elements = 192 bits (six words) -> eight int8x4 words
__device__ __forceinline__ void decode32_w6(const uint32_t (&p)[6], uint32_t (&o)[8]) {
    o[0] = decode6<0>(p[0], p[1]); o[1] = decode6<3>(p[0], p[1]); o[2] = decode6<2>(p[1], p[2]); o[3] = decode6<1>(p[2], p[3]);
    o[4] = decode6<0>(p[3], p[4]); o[5] = decode6<3>(p[3], p[4]); o[6] = decode6<2>(p[4], p[5]); o[7] = decode6<1>(p[5], p[5]);
}

// Result of one output: exact acc Q (optional) and the MF16 code (OA: the codes are written by the MF16-A epilogue, only the exact value here).
template <bool OA = false>
__device__ __forceinline__ void put(const Args& a, size_t idx, int64_t acc, int64_t qa) {
    const __int128 v = (__int128)acc * qa;
    if (a.out_hi) { a.out_hi[idx] = int64_t(v >> 64); a.out_lo[idx] = uint64_t(v); }
    if (!OA) a.out_code[idx] = round_mf16(v * (__int128)a.mt, a.E);
}
// MF16-A: the scale byte that the output acc Q needs, and its code under the byte c of its block. qm = Q mt (|qm| < 2^44) and N = acc qm, |N| < 2^102.
__device__ __forceinline__ u128 mag_a(int64_t acc, int64_t qm) {
    const uint64_t m = acc < 0 ? uint64_t(0) - uint64_t(acc) : uint64_t(acc), t = qm < 0 ? uint64_t(0) - uint64_t(qm) : uint64_t(qm);
    return u128(m) * t;
}
__device__ __forceinline__ uint16_t code_a(const Args& a, int64_t acc, int64_t qm, uint32_t c) { return mf16a_code((__int128)acc * (__int128)qm, a.E, c); }
// Scale bytes and padding of the tokens n < N for the block b of M outputs (written by one thread per token): the byte, and after the last block the zero bytes up to the stride.
__device__ __forceinline__ void store_scale_a(const Args& a, size_t n, size_t b, uint32_t c) {
    a.out_scale[n * a.ss + b] = uint8_t(c);
    if ((b + 1) * 32 >= a.M) for (size_t k = b + 1; k < a.ss; ++k) a.out_scale[n * a.ss + k] = 0;
}
// acc += T (d0 + 2 d1) for a block of B elements, d0 and d1 the dp4a sums over the two activation planes. MF4: |d0| <= 32 * 8 * 127 and |d1| <= 32 * 8 * 91 fit 16 bits
// signed, so every plane is weighted by one 16 x 16 multiply-add (T and 2 T < 2^16); MF6 sums can exceed 16 bits and use the 32-bit product.
template <int W, int WD> __device__ __forceinline__ void block_acc(int& acc, const uint32_t* w, const uint32_t* x0, const uint32_t* x1, int ta) {
    int d0 = 0, d1 = 0;
#pragma unroll
    for (int t = 0; t < WD; ++t) { d0 = dp4a(w[t], x0[t], d0); d1 = dp4a(w[t], x1[t], d1); }
#ifdef BSMF_MUTATE_D16                                     // test build: the plane sums merged before the 16-bit product (violates the bound, the tests must fail)
    if constexpr (W == 4) acc += int(int16_t(d0 + (d1 << 1))) * int(uint16_t(ta));
#else
    if constexpr (W == 4) acc += int(int16_t(d0)) * int(uint16_t(ta)) + int(int16_t(d1)) * int(uint16_t(ta << 1));
#endif
    else acc += (d0 + (d1 << 1)) * ta;
}
// Exact sum as a double word of two 32-bit registers: dw += t 2^x (t a signed 32-bit integer, x < 32).
struct DW { uint32_t lo, hi; };
__device__ __forceinline__ void dw_add_shifted(DW& a, int t, uint32_t x) {
    const uint32_t tl = uint32_t(t) << x, th = __funnelshift_l(uint32_t(t), uint32_t(t >> 31), x);       // (sign : t) << x
    asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;" : "+r"(a.lo), "+r"(a.hi) : "r"(tl), "r"(th));
}
__device__ __forceinline__ int64_t dw_value(const DW& a) { return int64_t((uint64_t(a.hi) << 32) | a.lo); }
// A block J with the scale byte sb: S is its weighted sum (blocks of 32 weights: already multiplied by mu through the weights, MUF = true).
template <bool MUF> __device__ __forceinline__ void fold_block(DW& acc, int s, uint32_t sb) { dw_add_shifted(acc, MUF ? s : s * int(8 + (sb & 7)), (sb >> 3) & 15); }

// ---------------------------------------------------------------- GEMV: R rows per warp share every activation word loaded; each lane handles chunks of 32 elements.
template <int W, int B, int N, int R>
__global__ void gemv_kernel(const Args a) {
    constexpr int PER = 32 / B;
    __shared__ int32_t sT[16];
    if (threadIdx.x < 16) sT[threadIdx.x] = a.tabT[threadIdx.x];
    __syncthreads();
    const size_t row0 = (size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= a.M) return;
    const int lane = threadIdx.x & 31;
    DW acc[R][N];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int n = 0; n < N; ++n) acc[r][n] = DW{0, 0};
    const uint8_t* ep[R]; const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { const size_t row = min(row0 + r, a.M - 1); ep[r] = a.elem + row * a.el_stride; rp[r] = a.rel + row * a.rel_stride; }
    const size_t chunks = a.K / 32;
    for (size_t c = lane; c < chunks; c += 32) {
        uint32_t w[R][8]; int ta[R][PER];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t rc;                                  // relative codes of this chunk, PER nibbles
            if (B == 8) rc = *reinterpret_cast<const uint16_t*>(rp[r] + c * 2);
            else if (B == 16) rc = rp[r][c];
            else rc = (rp[r][c >> 1] >> ((c & 1) * 4)) & 15;
            if constexpr (W == 4) decode32_w4(__ldg(reinterpret_cast<const uint4*>(ep[r] + c * 16)), w[r]);
            else {
                uint32_t p[6]; const uint2* q = reinterpret_cast<const uint2*>(ep[r] + c * 24);
#pragma unroll
                for (int i = 0; i < 3; ++i) { const uint2 t = __ldg(q + i); p[2 * i] = t.x; p[2 * i + 1] = t.y; }
                decode32_w6(p, w[r]);
            }
#pragma unroll
            for (int j = 0; j < PER; ++j) ta[r][j] = sT[(rc >> (4 * j)) & 15];
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const uint4* xw0 = reinterpret_cast<const uint4*>(a.xk0 + size_t(n) * a.K + c * 32); const uint4* xw1 = reinterpret_cast<const uint4*>(a.xk1 + size_t(n) * a.K + c * 32);
            const uint4 p0 = __ldg(xw0), p1 = __ldg(xw0 + 1), q0 = __ldg(xw1), q1 = __ldg(xw1 + 1);
            const uint32_t sb = __ldg(a.xs + size_t(n) * a.xs_stride + c);
            const uint32_t x0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, x1[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s = 0;
#pragma unroll
                for (int j = 0; j < PER; ++j) block_acc<W, B / 4>(s, &w[r][j * (B / 4)], &x0[j * (B / 4)], &x1[j * (B / 4)], B == 32 ? ta[r][j] * int(8 + (sb & 7)) : ta[r][j]);
                fold_block<B == 32>(acc[r][n], s, sb);
            }
        }
    }
    // Reduction over the 32 lanes by recursive halving: at every step a lane hands the half of its values that its partner keeps, so V values
    // cost V - 1 exchanges instead of 5 V; the last steps sum the remaining value over the lanes that own the same index.
    constexpr int V = R * N, Vp = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32, LG = Vp == 1 ? 0 : Vp == 2 ? 1 : Vp == 4 ? 2 : Vp == 8 ? 3 : Vp == 16 ? 4 : 5;
    int64_t v[Vp];
#pragma unroll
    for (int k = 0; k < Vp; ++k) { v[k] = 0; if (k < V) v[k] = dw_value(acc[k / N][k % N]); }
#pragma unroll
    for (int s = 0; s < LG; ++s) {
        const int half = Vp >> (s + 1), o = 16 >> s;
        const bool up = (lane & o) != 0;
#pragma unroll
        for (int t = 0; t < Vp / 2; ++t) {
            if (t >= half) break;
            const int64_t send = up ? v[t] : v[t + half], keep = up ? v[t + half] : v[t];
            v[t] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
        }
    }
    int64_t x = v[0];
#pragma unroll
    for (int o = 16 >> LG; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    const int idx = LG == 0 ? 0 : (lane >> (5 - LG)) & (Vp - 1);
    if ((lane & (31 >> LG)) == 0 && idx < V) {
        const int r = idx / N, n = idx % N; const size_t row = row0 + r;
        if (row < a.M) put(a, row * N + n, x, a.tabQ[a.rowcode[row]]);
    }
}

// MF16-A: a CTA of NW warps covers the 32 rows of one scale block, a warp R rows at a time (G = 32 / (R NW) groups of rows one after the other, R = 2 or 4).
#ifndef BSMF_GEMV_NW
#define BSMF_GEMV_NW 4
#endif
static_assert(BSMF_GEMV_NW == 1 || BSMF_GEMV_NW == 2 || BSMF_GEMV_NW == 4 || BSMF_GEMV_NW == 8, "warps per CTA of the MF16-A GEMV kernel must divide 32 / R");
template <int R> __host__ __device__ constexpr int gemv_warps() { return BSMF_GEMV_NW < 32 / R ? BSMF_GEMV_NW : 32 / R; }
template <int W, int B, int N, int R>
__global__ void __launch_bounds__(gemv_warps<R>() * 32) gemv_kernel_a(const Args a) {
    constexpr int PER = 32 / B, NW = gemv_warps<R>(), G = 32 / (R * NW);
    static_assert(R >= 2, "the MF16-A kernel needs R >= 2");
    __shared__ int32_t sT[16];
    __shared__ uint32_t sMax[N];                              // the largest scale byte needed by the rows of the block, per column
    __shared__ int64_t sX[G * NW * 32];                       // the exact sums of the groups, held until the block scale is known
    if (threadIdx.x < 16) sT[threadIdx.x] = a.tabT[threadIdx.x];
    if (threadIdx.x < N) sMax[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    constexpr int V = R * N, Vp = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32, LG = Vp == 1 ? 0 : Vp == 2 ? 1 : Vp == 4 ? 2 : Vp == 8 ? 3 : Vp == 16 ? 4 : 5;
    const int idx = LG == 0 ? 0 : (lane >> (5 - LG)) & (Vp - 1);
    const bool own = (lane & (31 >> LG)) == 0 && idx < V;          // this lane holds the sum of output (r, n) after the reduction
    const int ro = idx / N, no = idx % N;                         // output (row of the warp, column) of this lane
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const size_t row0 = size_t(blockIdx.x) * 32 + size_t(g * NW + int(threadIdx.x / 32)) * R;     // every warp takes part in the exchange; one past the last row runs no chunks
        DW acc[R][N];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int n = 0; n < N; ++n) acc[r][n] = DW{0, 0};
        const uint8_t* ep[R]; const uint8_t* rp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { const size_t row = min(row0 + r, a.M - 1); ep[r] = a.elem + row * a.el_stride; rp[r] = a.rel + row * a.rel_stride; }
        const size_t chunks = row0 >= a.M ? 0 : a.K / 32;
        for (size_t c = lane; c < chunks; c += 32) {
            uint32_t w[R][8]; int ta[R][PER];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t rc;                                  // relative codes of this chunk, PER nibbles
                if (B == 8) rc = *reinterpret_cast<const uint16_t*>(rp[r] + c * 2);
                else if (B == 16) rc = rp[r][c];
                else rc = (rp[r][c >> 1] >> ((c & 1) * 4)) & 15;
                if constexpr (W == 4) decode32_w4(__ldg(reinterpret_cast<const uint4*>(ep[r] + c * 16)), w[r]);
                else {
                    uint32_t p[6]; const uint2* q = reinterpret_cast<const uint2*>(ep[r] + c * 24);
#pragma unroll
                    for (int i = 0; i < 3; ++i) { const uint2 t = __ldg(q + i); p[2 * i] = t.x; p[2 * i + 1] = t.y; }
                    decode32_w6(p, w[r]);
                }
#pragma unroll
                for (int j = 0; j < PER; ++j) ta[r][j] = sT[(rc >> (4 * j)) & 15];
            }
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const uint4* xw0 = reinterpret_cast<const uint4*>(a.xk0 + size_t(n) * a.K + c * 32); const uint4* xw1 = reinterpret_cast<const uint4*>(a.xk1 + size_t(n) * a.K + c * 32);
                const uint4 p0 = __ldg(xw0), p1 = __ldg(xw0 + 1), q0 = __ldg(xw1), q1 = __ldg(xw1 + 1);
                const uint32_t sb = __ldg(a.xs + size_t(n) * a.xs_stride + c);
                const uint32_t x0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, x1[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int s = 0;
#pragma unroll
                    for (int j = 0; j < PER; ++j) block_acc<W, B / 4>(s, &w[r][j * (B / 4)], &x0[j * (B / 4)], &x1[j * (B / 4)], B == 32 ? ta[r][j] * int(8 + (sb & 7)) : ta[r][j]);
                    fold_block<B == 32>(acc[r][n], s, sb);
                }
            }
        }
        // Reduction over the 32 lanes by recursive halving: at every step a lane hands the half of its values that its partner keeps, so V values
        // cost V - 1 exchanges instead of 5 V; the last steps sum the remaining value over the lanes that own the same index.
        int64_t v[Vp];
#pragma unroll
        for (int k = 0; k < Vp; ++k) { v[k] = 0; if (k < V) v[k] = dw_value(acc[k / N][k % N]); }
#pragma unroll
        for (int s = 0; s < LG; ++s) {
            const int half = Vp >> (s + 1), o = 16 >> s;
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int t = 0; t < Vp / 2; ++t) {
                if (t >= half) break;
                const int64_t send = up ? v[t] : v[t + half], keep = up ? v[t + half] : v[t];
                v[t] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
            }
        }
        int64_t x = v[0];
#pragma unroll
        for (int o = 16 >> LG; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
        const size_t row = row0 + ro;
        if (own && row < a.M) {
            // exact value; the scale byte this output needs goes into the block maximum, the sum waits in shared memory for the block scale
            const int64_t qa = a.tabQ[a.rowcode[row]];
            put<true>(a, row * N + no, x, qa); atomicMax(&sMax[no], mf16a_need(mag_a(x, qa * a.mt), a.E + 3)); sX[g * NW * 32 + threadIdx.x] = x;
        }
    }
    __syncthreads();
    for (int g = 0; g < G; ++g) {                               // the codes with the block scale
        const size_t row = size_t(blockIdx.x) * 32 + size_t(g * NW + int(threadIdx.x / 32)) * R + ro;
        if (own && row < a.M) a.out_code[size_t(no) * a.ys + row] = code_a(a, sX[g * NW * 32 + threadIdx.x], a.tabQ[a.rowcode[row]] * a.mt, sMax[no]);
    }
    if (threadIdx.x < N) {                                      // one thread per column: the scale byte, and after the last block the zero padding of the row
        store_scale_a(a, threadIdx.x, blockIdx.x, sMax[threadIdx.x]);
        if ((size_t(blockIdx.x) + 1) * 32 >= a.M) for (size_t k = a.M; k < a.ys; ++k) a.out_code[size_t(threadIdx.x) * a.ys + k] = 0;
    }
}

// WD consecutive 32-bit words from shared memory as vector loads (the address is 8- or 16-byte aligned).
template <int WD>
__device__ __forceinline__ void lds_words(const void* p, uint32_t (&o)[WD]) {
    if constexpr (WD == 2) { const uint2 v = *reinterpret_cast<const uint2*>(p); o[0] = v.x; o[1] = v.y; }
    else {
#pragma unroll
        for (int h = 0; h < WD / 4; ++h) { const uint4 v = reinterpret_cast<const uint4*>(p)[h]; o[4 * h] = v.x; o[4 * h + 1] = v.y; o[4 * h + 2] = v.z; o[4 * h + 3] = v.w; }
    }
}

// ---------------------------------------------------------------- MF16-A epilogue of the tiled kernels
// A thread (tx = tid & 15, ty = tid >> 4) holds the exact sums of rows ty + 16 i, i < NI, and columns tx + 16 j, j < 4, of its CTA tile; the rows 32 b .. 32 b + 31 of the tile
// (a scale block) are i = 2 b, 2 b + 1 of all 16 values of ty, which are 8 warps (a warp has two ty, lanes xor 16). Per column the scale byte of a block is the maximum of the bytes
// needed by its 32 rows: the two rows of the thread, the lane xor 16, and an atomic maximum in shared memory over the warps. The codes are then rounded from the registers into a
// shared tile [column][row] and stored as 16-byte vectors (8 rows of one token, contiguous in Y[n][m]); rows past M are zero codes and absent in the maximum.
constexpr int EPAD = 40;                                    // halfwords per column of the staging tile (80 bytes)
template <int NI, bool ON>                                  // (ON only makes the call depend on the template parameter of the kernel, so that the static kernels do not instantiate it)
__device__ __forceinline__ void epilogue_a(const Args& a, const DW (&acc)[NI][4], size_t row0, size_t col0, size_t N, int tid, uint32_t (*sBlk)[64], uint16_t (*sY)[64][EPAD]) {
    static_assert(ON, "MF16-A epilogue");
    constexpr int NBK = NI / 2;
    const int tx = tid & 15, ty = tid >> 4;
    int64_t qm[NI];                                         // Q mt of the rows (0 past M)
#pragma unroll
    for (int i = 0; i < NI; ++i) { const size_t row = row0 + ty + 16 * i; qm[i] = row < a.M ? a.tabQ[a.rowcode[row]] * a.mt : 0; }
#pragma unroll
    for (int b = 0; b < NBK; ++b)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u128 key = 0;                                   // the larger magnitude of the thread's two rows of the block: the byte is monotone in it
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = 2 * b + ii;
                if (row0 + ty + 16 * i < a.M && col0 + tx + 16 * j < N) { const u128 P = mag_a(dw_value(acc[i][j]), qm[i]); key = P > key ? P : key; }
            }
            uint32_t m = mf16a_need(key, a.E + 3);
            m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
            if ((tid & 16) == 0) atomicMax(&sBlk[b][tx + 16 * j], m);
        }
    __syncthreads();
    if (tid < NBK * 64) {
        const int b = tid >> 6, c = tid & 63; const size_t col = col0 + c, brow = row0 + 32 * size_t(b);
        if (col < N && brow < a.M) store_scale_a(a, col, brow / 32, sBlk[b][c]);
    }
#pragma unroll
    for (int b = 0; b < NBK; ++b) {
        uint16_t (*y)[EPAD] = sY[b & 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = sBlk[b][tx + 16 * j];
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = 2 * b + ii; const size_t row = row0 + ty + 16 * i;
                const bool ok = row < a.M && col0 + tx + 16 * j < N;
                y[tx + 16 * j][ty + 16 * ii] = ok ? code_a(a, dw_value(acc[i][j]), qm[i], c) : uint16_t(0);
                if (ok && a.out_hi) put<true>(a, row * N + col0 + tx + 16 * j, dw_value(acc[i][j]), a.tabQ[a.rowcode[row]]);
            }
        }
        __syncthreads();
        const int cc = tid >> 2, q = tid & 3; const size_t col = col0 + cc, m0 = row0 + 32 * size_t(b) + 8 * q;
        if (col < N && m0 < a.M) *reinterpret_cast<uint4*>(a.out_code + col * a.ys + m0) = *reinterpret_cast<const uint4*>(&y[cc][8 * q]);
    }
}

// ---------------------------------------------------------------- GEMM, 64 x 64 outputs per block, 4 x 4 per thread (any N)
constexpr int GBM = 64, GBN = 64, GKT = 128, GTM = 4, GTN = 4, GPAD = GKT + 16, GNT = 256, GTX = 16;
template <int W, int B, bool OA>
__global__ void gemm_kernel(const Args a, size_t N) {
    constexpr int NB = GKT / B, PER = 32 / B, WD = B / 4;
    __shared__ __align__(16) int8_t sA[GBM][GPAD];
    __shared__ __align__(16) int8_t sX0[GBN][GPAD];
    __shared__ __align__(16) int8_t sX1[GBN][GPAD];
    __shared__ uint16_t sTa[GBM][NB + 1];
    __shared__ uint8_t sSB[GBN][4];
    __shared__ int32_t sT[16];
    __shared__ uint32_t sBlk[OA ? GBM / 32 : 1][64];                // MF16-A: scale bytes of the blocks of the tile, per column
    __shared__ __align__(16) uint16_t sY[OA ? 2 : 1][64][EPAD];     // MF16-A: staging of the codes
    const int tx = threadIdx.x & (GTX - 1), ty = threadIdx.x / GTX, tid = threadIdx.x;
    const size_t row0 = size_t(blockIdx.y) * GBM, col0 = size_t(blockIdx.x) * GBN;
    if (tid < 16) sT[tid] = a.tabT[tid];
    if (OA && tid < GBM / 32 * 64) sBlk[tid >> 6][tid & 63] = 0;
    DW acc[GTM][GTN];
#pragma unroll
    for (int i = 0; i < GTM; ++i)
#pragma unroll
        for (int j = 0; j < GTN; ++j) acc[i][j] = DW{0, 0};
    const size_t chunks = a.K / 32;
    for (size_t k0 = 0; k0 < a.K; k0 += GKT) {
        __syncthreads();
        // weights: GBM rows x 4 chunks of 32 elements; scale bytes of the activation blocks: GBN columns x 4 chunks
        {
            const int r = tid >> 2, cc = tid & 3;
            const size_t c = k0 / 32 + cc, row = min(row0 + r, a.M - 1), col = min(col0 + r, N - 1);
            sSB[r][cc] = c < chunks ? a.xs[col * a.xs_stride + c] : 0;
            uint32_t w[8]; uint4 o0 = make_uint4(0, 0, 0, 0), o1 = o0;
            if (c < chunks) {
                const uint8_t* ep = a.elem + row * a.el_stride; const uint8_t* rp = a.rel + row * a.rel_stride;
                if constexpr (W == 4) decode32_w4(__ldg(reinterpret_cast<const uint4*>(ep + c * 16)), w);
                else {
                    uint32_t p[6]; const uint2* q = reinterpret_cast<const uint2*>(ep + c * 24);
#pragma unroll
                    for (int i = 0; i < 3; ++i) { const uint2 u = __ldg(q + i); p[2 * i] = u.x; p[2 * i + 1] = u.y; }
                    decode32_w6(p, w);
                }
                o0 = make_uint4(w[0], w[1], w[2], w[3]); o1 = make_uint4(w[4], w[5], w[6], w[7]);
                uint32_t rc;
                if (B == 8) rc = *reinterpret_cast<const uint16_t*>(rp + c * 2);
                else if (B == 16) rc = rp[c];
                else rc = (rp[c >> 1] >> ((c & 1) * 4)) & 15;
#pragma unroll
                for (int j = 0; j < PER; ++j) sTa[r][cc * PER + j] = uint16_t(sT[(rc >> (4 * j)) & 15]);
            } else {
#pragma unroll
                for (int j = 0; j < PER; ++j) sTa[r][cc * PER + j] = 0;
            }
            *reinterpret_cast<uint4*>(&sA[r][cc * 32]) = o0; *reinterpret_cast<uint4*>(&sA[r][cc * 32 + 16]) = o1;
        }
        // activations: 64 columns x 128 int8, two planes
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int task = tid + t * GNT, j = task >> 3, q = task & 7;
            const size_t col = min(col0 + j, N - 1), k = k0 + q * 16;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            if (k < a.K) { v0 = __ldg(reinterpret_cast<const uint4*>(a.xk0 + col * a.K + k)); v1 = __ldg(reinterpret_cast<const uint4*>(a.xk1 + col * a.K + k)); }
            *reinterpret_cast<uint4*>(&sX0[j][q * 16]) = v0; *reinterpret_cast<uint4*>(&sX1[j][q * 16]) = v1;
        }
        __syncthreads();
#pragma unroll 1
        for (int cc = 0; cc < 4; ++cc) {
            int s[GTM][GTN], mu[GTN];
#pragma unroll
            for (int i = 0; i < GTM; ++i)
#pragma unroll
                for (int j = 0; j < GTN; ++j) s[i][j] = 0;
#pragma unroll
            for (int j = 0; j < GTN; ++j) mu[j] = int(8 + (sSB[tx + GTX * j][cc] & 7));
#pragma unroll 1
            for (int jb = 0; jb < PER; ++jb) {
                const int blk = cc * PER + jb;
                uint32_t xv0[GTN][WD], xv1[GTN][WD];
#pragma unroll
                for (int j = 0; j < GTN; ++j) { lds_words<WD>(&sX0[tx + GTX * j][blk * B], xv0[j]); lds_words<WD>(&sX1[tx + GTX * j][blk * B], xv1[j]); }
#pragma unroll
                for (int i = 0; i < GTM; ++i) {
                    uint32_t av[WD];
                    lds_words<WD>(&sA[ty + 16 * i][blk * B], av);
                    const int ta = sTa[ty + 16 * i][blk];
#pragma unroll
                    for (int j = 0; j < GTN; ++j) block_acc<W, WD>(s[i][j], av, xv0[j], xv1[j], B == 32 ? ta * mu[j] : ta);
                }
            }
#pragma unroll
            for (int j = 0; j < GTN; ++j) {
                const uint32_t sb = sSB[tx + GTX * j][cc];
#pragma unroll
                for (int i = 0; i < GTM; ++i) fold_block<B == 32>(acc[i][j], s[i][j], sb);
            }
        }
    }
    if constexpr (OA) {
        epilogue_a<GTM, OA>(a, acc, row0, col0, N, tid, sBlk, sY);
    } else {
#pragma unroll
        for (int i = 0; i < GTM; ++i) {
            const size_t row = row0 + ty + 16 * i;
            if (row >= a.M) continue;
            const int64_t qa = a.tabQ[a.rowcode[row]];
#pragma unroll
            for (int j = 0; j < GTN; ++j) {
                const size_t col = col0 + tx + GTX * j;
                if (col >= N) continue;
                put(a, row * N + col, dw_value(acc[i][j]), qa);
            }
        }
    }
}

// ---------------------------------------------------------------- GEMM, 128 x 64 outputs per block, 8 x 4 per thread (N >= 64)
// One tile is one activation block J of 32 elements: the weighted sums of its blocks go to int32, then (S mu) 2^x is added to the int64 sums of the outputs.
// Tiles of 32 elements are arrays of uint4 [16-element group][row], so 16 consecutive lanes read 16 consecutive vectors without conflicts.
// Tile t + 1 is decoded from registers at the start of iteration t and the raw data of tile t + 2 is loaded right after: one barrier per tile.
constexpr int HBM = 128, HBN = 64, HKT = 32, HNT = 256;
template <int W, int B, bool OA>
__global__ void gemm_big_kernel(const Args a, size_t N) {
    constexpr int NBLK = HKT / B, WD = B / 4, TPW = 16 / NBLK;                  // blocks per tile, words per block and plane, tiles per 64-bit window of codes
    constexpr int JP = B == 32 ? 2 : 4;                                          // columns of the thread tile per pass: the operands of a pass fill about 32 registers
    __shared__ uint4 sA[2][2][HBM], sX0[2][2][HBN], sX1[2][2][HBN];
    __shared__ uint32_t sTa[2][NBLK][HBM], sSB[2][HBN];
    __shared__ int32_t sT[16];
    __shared__ uint32_t sBlk[OA ? HBM / 32 : 1][64];                            // MF16-A: scale bytes of the blocks of the tile, per column
    __shared__ __align__(16) uint16_t sY[OA ? 2 : 1][64][EPAD];                // MF16-A: staging of the codes
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;                  // outputs: rows ty + 16 i, columns tx + 16 j
    const size_t row0 = size_t(blockIdx.y) * HBM, col0 = size_t(blockIdx.x) * HBN;
    if (tid < 16) sT[tid] = a.tabT[tid];
    if (OA && tid < HBM / 32 * 64) sBlk[tid >> 6][tid & 63] = 0;
    const int ldrow = tid >> 1, half = tid & 1;                                 // weight loads: row and half of the 32 elements
    const int xcol = tid >> 2, xq = tid & 3;                                    // activation loads: column and quarter (8 elements) of the 32 elements
    const size_t arow = min(row0 + ldrow, a.M - 1), xc = min(col0 + xcol, N - 1);
    const uint8_t* pa = a.elem + arow * a.el_stride + (W == 4 ? 8 : 12) * half;
    const int8_t* px0 = a.xk0 + xc * a.K + 8 * xq; const int8_t* px1 = a.xk1 + xc * a.K + 8 * xq;
    const uint8_t* psb = a.xs + xc * a.xs_stride;
    const unsigned long long* prc = reinterpret_cast<const unsigned long long*>(a.rel + arow * a.rel_stride);
    const size_t tiles = a.K / HKT;
    uint32_t ra0 = 0, ra1 = 0, ra2 = 0, rc = 0, rsb = 0; uint2 rx0, rx1; unsigned long long rcv = 0;
    auto load = [&](size_t t) {                                                  // raw data of tile t into registers
        if constexpr (W == 4) { const uint2 v = __ldg(reinterpret_cast<const uint2*>(pa + t * 16)); ra0 = v.x; ra1 = v.y; }
        else { const uint32_t* q = reinterpret_cast<const uint32_t*>(pa + t * 24); ra0 = __ldg(q); ra1 = __ldg(q + 1); ra2 = __ldg(q + 2); }
        rx0 = __ldg(reinterpret_cast<const uint2*>(px0 + t * HKT)); rx1 = __ldg(reinterpret_cast<const uint2*>(px1 + t * HKT));
        if (xq == 0) rsb = __ldg(psb + t);
        if (half == 0) {                                                         // relative codes: a 64-bit window of 16 nibbles, shifted by the NBLK codes of a tile
            if ((t & (TPW - 1)) == 0) rcv = __ldg(prc + t / TPW);
            rc = uint32_t(rcv & ((1ull << (4 * NBLK)) - 1)); rcv >>= 4 * NBLK;
        }
    };
    auto decode = [&](int buf) {                                                 // the loaded tile into shared buffer buf
        uint4 o;
        if constexpr (W == 4) { uint32_t w0, w1, w2, w3; decode4(ra0, w0, w1); decode4(ra1, w2, w3); o = make_uint4(w0, w1, w2, w3); }
        else o = make_uint4(decode6<0>(ra0, ra1), decode6<3>(ra0, ra1), decode6<2>(ra1, ra2), decode6<1>(ra2, ra2));
        sA[buf][half][ldrow] = o;
        reinterpret_cast<uint2*>(&sX0[buf][xq >> 1][xcol])[xq & 1] = rx0; reinterpret_cast<uint2*>(&sX1[buf][xq >> 1][xcol])[xq & 1] = rx1;
        if (xq == 0) sSB[buf][xcol] = rsb;
        if (half == 0) {
#pragma unroll
            for (int q = 0; q < NBLK; ++q) sTa[buf][q][ldrow] = uint32_t(sT[(rc >> (4 * q)) & 15]);
        }
    };
    DW acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = DW{0, 0};
    __syncthreads();                                                             // sT
    load(0); decode(0);
    if (tiles > 1) load(1);
    __syncthreads();
    for (size_t t = 0; t < tiles; ++t) {
        if (t + 1 < tiles) { decode(int((t + 1) & 1)); if (t + 2 < tiles) load(t + 2); }
        const int buf = int(t & 1);
        int s[8][4], mu[4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) mu[j] = int(8 + (sSB[buf][tx + 16 * j] & 7));
#pragma unroll 1
        for (int blk = 0; blk < NBLK; ++blk) {
            int ta[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) ta[i] = int(sTa[buf][blk][ty + 16 * i]);
#pragma unroll
            for (int jp = 0; jp < 4; jp += JP) {
                uint32_t b0[JP][WD], b1[JP][WD];
#pragma unroll
                for (int jj = 0; jj < JP; ++jj) {
                    const int c = tx + 16 * (jp + jj);
                    if constexpr (B == 8) { const uint4 v = sX0[buf][blk >> 1][c], u = sX1[buf][blk >> 1][c]; const bool hi = blk & 1; b0[jj][0] = hi ? v.z : v.x; b0[jj][1] = hi ? v.w : v.y; b1[jj][0] = hi ? u.z : u.x; b1[jj][1] = hi ? u.w : u.y; }
                    else if constexpr (B == 16) { const uint4 v = sX0[buf][blk][c], u = sX1[buf][blk][c]; b0[jj][0] = v.x; b0[jj][1] = v.y; b0[jj][2] = v.z; b0[jj][3] = v.w; b1[jj][0] = u.x; b1[jj][1] = u.y; b1[jj][2] = u.z; b1[jj][3] = u.w; }
                    else {
                        const uint4 v = sX0[buf][0][c], v2 = sX0[buf][1][c], u = sX1[buf][0][c], u2 = sX1[buf][1][c];
                        b0[jj][0] = v.x; b0[jj][1] = v.y; b0[jj][2] = v.z; b0[jj][3] = v.w; b0[jj][4] = v2.x; b0[jj][5] = v2.y; b0[jj][6] = v2.z; b0[jj][7] = v2.w;
                        b1[jj][0] = u.x; b1[jj][1] = u.y; b1[jj][2] = u.z; b1[jj][3] = u.w; b1[jj][4] = u2.x; b1[jj][5] = u2.y; b1[jj][6] = u2.z; b1[jj][7] = u2.w;
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = ty + 16 * i;
                    uint32_t av[WD];
                    if constexpr (B == 8) { const uint4 v = sA[buf][blk >> 1][r]; const bool hi = blk & 1; av[0] = hi ? v.z : v.x; av[1] = hi ? v.w : v.y; }
                    else if constexpr (B == 16) { const uint4 v = sA[buf][blk][r]; av[0] = v.x; av[1] = v.y; av[2] = v.z; av[3] = v.w; }
                    else { const uint4 v = sA[buf][0][r], u = sA[buf][1][r]; av[0] = v.x; av[1] = v.y; av[2] = v.z; av[3] = v.w; av[4] = u.x; av[5] = u.y; av[6] = u.z; av[7] = u.w; }
#pragma unroll
                    for (int jj = 0; jj < JP; ++jj) block_acc<W, WD>(s[i][jp + jj], av, b0[jj], b1[jj], B == 32 ? ta[i] * mu[jp + jj] : ta[i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t sb = sSB[buf][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 8; ++i) fold_block<B == 32>(acc[i][j], s[i][j], sb);
        }
        __syncthreads();
    }
    if constexpr (OA) {
        epilogue_a<8, OA>(a, acc, row0, col0, N, tid, sBlk, sY);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t row = row0 + ty + 16 * i;
            if (row >= a.M) continue;
            const int64_t qa = a.tabQ[a.rowcode[row]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t col = col0 + tx + 16 * j;
                if (col >= N) continue;
                put(a, row * N + col, dw_value(acc[i][j]), qa);
            }
        }
    }
}

template <int W, int B, int N, int R> inline void launch_gemv(const Args& a, cudaStream_t st) {
    if (a.out_scale) {                                // MF16-A: one CTA per block of 32 rows
        gemv_kernel_a<W, B, N, (R >= 2 ? R : 2)><<<unsigned((a.M + 31) / 32), gemv_warps<(R >= 2 ? R : 2)>() * 32, 0, st>>>(a);
        BSMF_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int threads = 128; const size_t rows_per_block = size_t(threads / 32) * R;
    gemv_kernel<W, B, N, R><<<unsigned((a.M + rows_per_block - 1) / rows_per_block), threads, 0, st>>>(a);
    BSMF_CUDA_CHECK(cudaGetLastError());
}
// R rows per warp: 1, 2, or 4 (4 only for up to four activation rows; larger tiles lose to register pressure). MF16-A: at least 2.
template <int W, int B, int N> void run_gemv(const Args& a, int R, cudaStream_t st) {
    if (N <= 4 && R >= 4) launch_gemv<W, B, N, (N <= 4 ? 4 : 2)>(a, st);
    else if (R >= 2) launch_gemv<W, B, N, 2>(a, st);
    else launch_gemv<W, B, N, 1>(a, st);
}
template <int W, int B> void run_gemm(const Args& a, size_t N, cudaStream_t st) {
    if (N >= 64) {                                  // at least one full tile of columns: the 128 x 64 kernel
        const dim3 g(unsigned((N + HBN - 1) / HBN), unsigned((a.M + HBM - 1) / HBM));
        if (a.out_scale) gemm_big_kernel<W, B, true><<<g, HNT, 0, st>>>(a, N); else gemm_big_kernel<W, B, false><<<g, HNT, 0, st>>>(a, N);
        BSMF_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(unsigned((N + GBN - 1) / GBN), unsigned((a.M + GBM - 1) / GBM));
    if (a.out_scale) gemm_kernel<W, B, true><<<grid, GNT, 0, st>>>(a, N); else gemm_kernel<W, B, false><<<grid, GNT, 0, st>>>(a, N);
    BSMF_CUDA_CHECK(cudaGetLastError());
}
}} // namespace bsmf::cuda
#endif // BSMF_KERNELS_CUH
