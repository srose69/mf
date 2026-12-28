// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CUDA: shared parts, GEMV (1..8 vectors), split-K reduction, K = 0 path
// Requires mf.hpp. Build: nvcc -ccbin g++-12 -arch=sm_61 -O3 -std=c++17 (Pascal and newer).
// Not thread-safe: the split-K workspace, the prepared-B buffer and the SM count are process-wide statics tied to the
// current device, so use one device and one stream at a time (no multi-GPU or concurrent callers).
//
//   D = A * B^T,  A: M x K (weights), B: N x K (activations), D: M x N, row-major.
//   Accumulation is exact (integer), one rounding at the output. Results are bit-identical to
//   mf::ref::gemm (alpha = 1, beta = 0) and mf::ref::gemm_float. Blocked operands (Tensor::block() > 0):
//   sum_b Isa*Isb * (sum_k Ia*Ib) is computed in integers, nothing is dropped.
//
// Layout: DeviceTensor holds the weights in a private tile-interleaved layout (32 rows per tile; see DeviceTensor below),
// zero codes beyond cols so that K tails need no code, and the block scale rows padded to a multiple of 8 uint16.
//
// Integer structure (see gemm.cuh for the large-GEMM mapping):
//   dp4a   MF4/6/8 x MF4/6/8: PTX dp4a.s32.s32 on the lattice integer I = (-1)^S * (A[G] + J*D[G]).
//          kmax <= 127 (MF4-Q/U, MF6-U): the operand is one int8 slice, I itself.
//          wider (|I| <= 1184): two 7-bit slices I = Ih*128 + Il, Il in [0,127]. Only the wide operand is
//          sliced: 1, 2 or 4 dp4a per 4 MACs for (narrow,narrow), (narrow,wide)/(wide,narrow), (wide,wide).
//          Slices of 4 consecutive elements are packed into one 32-bit word with prmt; MF4 with one slice
//          is decoded by three prmt from register tables (no shared LUT).
//   int64  any MF16 operand: |I| < 2^17, products 32 x 32 -> 64 (mad.wide), int64 sums, int128 beyond.
// Exact accumulators: int32 slice sums are folded into int64 before 2^31 / (MACs * max term) is reached
// (KArgs::flush); block sums use an exact (pl, ph) split of the scale product; split-K partials are exact
// int128 per output reduced by a second kernel (no float atomics).
// Only Q/U formats exist, and all of them run on the GPU.
#ifndef MF_GEMV_CUH
#define MF_GEMV_CUH
#include "mf.hpp"
#include <cuda_runtime.h>
#include <string>

#define MF_CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace mf { namespace cuda {

// ---------------------------------------------------------------- device data
// Device layout (private to the CUDA code, built from the aligned host Tensor on upload):
//   weights / activations: 32-row tiles; tile t holds, for every 32-element group g, the groups of its 32 rows
//   back to back: byte offset ((t * ng + g) * 32 + lane) * gb, gb = 4 * width bytes per group, ng = pcols / 32.
//   A warp loading group g of 32 consecutive rows reads one contiguous 32 * gb bytes (fully coalesced).
//   block scales: ((t * nblk + b) * 32 + lane) uint16, so 32 rows read 64 contiguous bytes per block.
// Rows are padded to a multiple of 32 with zero codes / zero scales.
struct DeviceTensor {
    uint8_t* data = nullptr;
    uint16_t* bs = nullptr;
    size_t rows = 0, cols = 0, kp = 0, ng = 0, gb = 0, rows_pad = 0, nblk = 0, nbytes = 0;   // kp = pcols
    Format format = Format::MF8_Q;
    int scale = 0, block = 0, width = 8;
    DeviceTensor() = default;
    explicit DeviceTensor(const Tensor& t) : rows(t.rows()), cols(t.cols()), kp(t.pcols()), ng(t.pcols() / 32),
        gb(4 * size_t(t.width())), rows_pad((t.rows() + 31) / 32 * 32), nblk(t.blocks_per_row()),
        format(t.format()), scale(t.scale()), block(t.block()), width(t.width()) {
        if (block && block % 32) throw std::invalid_argument("CUDA: block must be a multiple of 32");
        if (block > 16384) throw std::invalid_argument("CUDA: block > 16384");
        nbytes = rows_pad * ng * gb;
        std::vector<uint8_t> h(nbytes + 64, 0);
        for (size_t r = 0; r < rows; ++r)
            for (size_t g = 0; g < ng; ++g)
                std::memcpy(h.data() + ((r / 32 * ng + g) * 32 + r % 32) * gb, t.row(r) + g * gb, gb);
        MF_CUDA_CHECK(cudaMalloc(&data, nbytes + 64));
        MF_CUDA_CHECK(cudaMemcpy(data, h.data(), nbytes + 64, cudaMemcpyHostToDevice));
        if (block && rows) {
            std::vector<uint16_t> sc(rows_pad / 32 * nblk * 32, 0);
            for (size_t r = 0; r < rows; ++r)
                for (size_t b = 0; b < nblk; ++b) sc[(r / 32 * nblk + b) * 32 + r % 32] = t.bscale(r, b);
            MF_CUDA_CHECK(cudaMalloc(&bs, sc.size() * 2));
            MF_CUDA_CHECK(cudaMemcpy(bs, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        }
    }
    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
    DeviceTensor(DeviceTensor&& o) noexcept { *this = std::move(o); }
    DeviceTensor& operator=(DeviceTensor&& o) noexcept {
        std::swap(data, o.data); std::swap(bs, o.bs); std::swap(rows, o.rows); std::swap(cols, o.cols);
        std::swap(kp, o.kp); std::swap(ng, o.ng); std::swap(gb, o.gb); std::swap(rows_pad, o.rows_pad);
        std::swap(nblk, o.nblk); std::swap(nbytes, o.nbytes); std::swap(format, o.format);
        std::swap(scale, o.scale); std::swap(block, o.block); std::swap(width, o.width);
        return *this;
    }
    ~DeviceTensor() { if (data) cudaFree(data); if (bs) cudaFree(bs); }
};

// Output target. kind: 0 - MF codes (uint16 per element), 1 - float32, 2 - fp16, 3 - bf16.
struct OutSpec {
    int kind = 0;
    Format dst = Format::MF8_Q; // for kind 0
    int scale = 0;              // output exponent for kind 0
    void* ptr = nullptr;        // device: M*N elements
    unsigned* flags = nullptr;  // device, OR of flags (OF/NX/UF); may be nullptr
};

// Kernel arguments (by value, < 4 KB).
struct KArgs {
    const uint8_t* a; const uint8_t* b;
    const uint16_t* as; const uint16_t* bsc;  // block scale codes or nullptr
    QU qa, qb, qd, qs;                        // formats of A, B, output and MF16-U (block scales)
    uint16_t lutA[256], lutB[256];            // lattice slices: byte 0 - Il (or I), byte 1 - Ih
    uint32_t M, N, K, Kp, block, nblk;
    uint32_t ng, gbA, gbB, rowsPA, rowsPB;    // groups per row, bytes per group (A, B), padded rows (A, B)
    uint32_t flush, cps;                      // int32 flush interval (groups/chunks), chunks per split (tile)
    int wa, wb, qacc, shift_out, out_kind;
    void* out; unsigned* flags;
    i128* ws;                                 // split-K partials [split][M*N] or nullptr
    const uint32_t* bp;                       // B decoded to slice words [n][group][slice][8] (k_gemm64)
    const uint32_t *ap, *bq;                  // A / B prepared in tile layout (k_gemm_pp), see k_prep
    uint32_t nck;                             // chunks of 2 groups
    const int32_t *sal, *sbl;                 // block scale lattice ints [block][padded row] (k_gemm_ppb)
    uint32_t rows128A, rows128B;              // padded row counts of the prepared tiles
};
static_assert(sizeof(KArgs) < 4000, "kernel parameter limit");
struct GemvPlan { int ngs, nbs, nsplit; size_t smem; };

// ---------------------------------------------------------------- device: shared functions
#ifdef __CUDACC__
namespace dev {
__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int r; asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
// 32 x 32 -> 64 bit signed product; mad.wide adds a 64-bit accumulator.
__device__ __forceinline__ int64_t mulw(int x, int y) {
    int64_t r; asm("mul.wide.s32 %0, %1, %2;" : "=l"(r) : "r"(x), "r"(y)); return r;
}
__device__ __forceinline__ int64_t madw(int x, int y, int64_t c) {
    int64_t r; asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(x), "r"(y), "l"(c)); return r;
}
__device__ __forceinline__ uint4 ldg128(const void* p) {
    uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint2 ldg64(const void* p) {
    uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
// Element k of a row (dense little-endian packing, w <= 16 bits); the buffer has >= 3 bytes of slack.
__device__ __forceinline__ uint32_t get_code(const uint8_t* row, size_t k, int w) {
    size_t bit = k * size_t(w), j = bit >> 3;
    uint32_t v = uint32_t(__ldg(row + j)) | uint32_t(__ldg(row + j + 1)) << 8 | uint32_t(__ldg(row + j + 2)) << 16;
    return (v >> (bit & 7)) & ((1u << w) - 1);
}
// Tile-interleaved addressing (see DeviceTensor): group g of a row, block scale index, element code.
__device__ __forceinline__ const uint8_t* gptr(const uint8_t* base, uint32_t row, uint32_t g, uint32_t ng, uint32_t gb) {
    return base + ((size_t(row >> 5) * ng + g) * 32 + (row & 31)) * gb;
}
__device__ __forceinline__ uint32_t sidx(uint32_t row, uint32_t b, uint32_t nblk) { return ((row >> 5) * nblk + b) * 32 + (row & 31); }
__device__ __forceinline__ uint32_t elem_code(const uint8_t* base, uint32_t row, uint32_t k, int w, uint32_t ng, uint32_t gb) {
    return get_code(gptr(base, row, k >> 5, ng, gb), k & 31, w);
}
__device__ __forceinline__ int32_t dec_sh(const int32_t* tA, const int32_t* tD, int logR, uint32_t sign, uint32_t code) {
    uint32_t m = code & (sign - 1), g = m >> logR, j = m & ((1u << logR) - 1);
    int32_t k = tA[g] + int32_t(j) * tD[g];
    return (code & sign) ? -k : k;
}
__device__ __forceinline__ u128 mag128(i128 x) { return x < 0 ? u128(0) - u128(x) : u128(x); }

// 64-bit key of |x| (same semantics as make_key, x < 2^64).
__device__ __forceinline__ Key make_key64(uint64_t x, int shift) {
    if (!x) return {0, false};
    if (shift >= 0) {
        if (shift >= 64 || x > (UINT64_MAX >> shift)) return {UINT64_MAX, true};
        return {x << shift, false};
    }
    const int n = -shift;
    if (n >= 64) return {0, true};
    const uint64_t a = x >> n;
    return {a, x != (a << n)};
}
// qu_encode with 32-bit arithmetic after the saturation test (twice <= 2 * kmax < 2^32): bit-identical results.
__device__ __forceinline__ Result qu_encode_fast(const QU& q, Key k, bool neg) {
    const uint32_t sgn = neg ? q.sign : 0u;
    const uint64_t kmax2 = 2ull * uint64_t(q.kmax);
    if (k.twice > kmax2 || (k.twice == kmax2 && k.sticky)) return {sgn | (q.sign - 1), OF | NX};
    const uint32_t tw = uint32_t(k.twice);
    int lo = 0, hi = q.nG - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (2u * uint32_t(q.A[mid]) <= tw) lo = mid; else hi = mid - 1;
    }
    const uint32_t rem2 = tw - 2u * uint32_t(q.A[lo]), d2 = 2u * uint32_t(q.D[lo]);
    const uint32_t j = rem2 / d2, r2 = rem2 - j * d2;
    const bool up = r2 > uint32_t(q.D[lo]) || (r2 == uint32_t(q.D[lo]) && k.sticky);
    const uint32_t mag = (uint32_t(lo) << q.logR) + j + (up ? 1u : 0u);
    const bool inexact = k.sticky || r2 != 0;
    return {sgn | mag, inexact ? (NX | (mag ? 0u : unsigned(UF))) : 0u};
}
// Store a result: sum is the exact sum, zneg is the sign of a zero sum.
__device__ __forceinline__ void store_out(const KArgs& a, size_t idx, i128 sum, bool zneg) {
    const bool neg = sum < 0 || (sum == 0 && zneg);
    Result r;
    if (a.out_kind == 0) {
        if (sum == 0) r = Result{neg ? a.qd.sign : 0u, 0u};
        else {
            const int sh = a.qacc + a.shift_out;
            const int64_t s64 = int64_t(sum);
            const Key key = i128(s64) == sum ? make_key64(s64 < 0 ? 0ull - uint64_t(s64) : uint64_t(s64), sh)
                                             : make_key(mag128(sum), sh);
            r = qu_encode_fast(a.qd, key, neg);
        }
        reinterpret_cast<uint16_t*>(a.out)[idx] = uint16_t(r.code);
    } else {
        Source s = a.out_kind == 1 ? Source::FP32 : a.out_kind == 2 ? Source::FP16 : Source::BF16;
        r = out_float(mag128(sum), neg, a.qacc, s);
        if (a.out_kind == 1) reinterpret_cast<uint32_t*>(a.out)[idx] = r.code;
        else reinterpret_cast<uint16_t*>(a.out)[idx] = uint16_t(r.code);
    }
    if (r.flags && a.flags) atomicOr(a.flags, r.flags);
}
// -0 for a zero sum: all K products are zero and each is negative (as ref::minus_zero).
__device__ bool zero_neg(const KArgs& a, size_t m, size_t n) {
    if (!a.K) return false;
    const uint32_t sa = 1u << (a.wa - 1), sb = 1u << (a.wb - 1);
    for (size_t k = 0; k < a.K; ++k) {
        uint32_t ca = elem_code(a.a, uint32_t(m), uint32_t(k), a.wa, a.ng, a.gbA), cb = elem_code(a.b, uint32_t(n), uint32_t(k), a.wb, a.ng, a.gbB);
        if ((ca & (sa - 1)) && (cb & (sb - 1))) return false;
        uint32_t s = ((ca >> (a.wa - 1)) ^ (cb >> (a.wb - 1))) & 1;
        if (a.block) s ^= ((a.as[sidx(uint32_t(m), uint32_t(k) / a.block, a.nblk)] ^ a.bsc[sidx(uint32_t(n), uint32_t(k) / a.block, a.nblk)]) >> 15) & 1;
        if (!s) return false;
    }
    return true;
}
// Final value of output (m, n): direct store, or a split-K partial into the workspace.
__device__ __forceinline__ void emit(const KArgs& a, uint32_t split, size_t m, size_t n, i128 v) {
    if (a.ws) a.ws[size_t(split) * a.M * a.N + m * a.N + n] = v;
    else store_out(a, m * a.N + n, v, v == 0 && zero_neg(a, m, n));
}
__device__ __forceinline__ i128 warp_sum(i128 v) { // result in every lane
    for (int off = 16; off; off >>= 1) {
        unsigned long long lo = (unsigned long long)v, hi = (unsigned long long)(v >> 64);
        lo = __shfl_xor_sync(0xffffffffu, lo, off); hi = __shfl_xor_sync(0xffffffffu, hi, off);
        v += i128((u128(hi) << 64) | lo);
    }
    return v;
}
// Signed lattice integer of a block scale from an MF16-U code.
__device__ __forceinline__ int32_t scale_lat(const int32_t* tA, const int32_t* tD, const QU& qs, uint32_t code) {
    return dec_sh(tA, tD, qs.logR, qs.sign, code);
}
// Left shifts of signed values (the shift is unsigned, the result wraps like the hardware shift).
__device__ __forceinline__ int64_t sl64(int64_t v, int n) { return int64_t(uint64_t(v) << n); }
__device__ __forceinline__ i128 sl128(i128 v, int n) { return i128(u128(v) << n); }
// Block contribution d * P, P = sa * sb (signed, |P| < 2^32), added exactly.
//   !WD: d fits int32; P = ph * 2^24 + pl with pl in [0, 2^24): two 32 x 32 -> 64 products into (c0, c1).
//   WD : d is a full int64 (very long blocks); the product goes straight to int128.
template <bool WD>
__device__ __forceinline__ void block_apply(int64_t d, int sa, int sb, int64_t& c0, int64_t& c1, i128& big) {
    if (WD) { big += i128(d) * mulw(sa, sb); return; }
    const uint32_t lo = uint32_t(sa) * uint32_t(sb);                      // the low 32 bits of the signed product
    const int hi = __mulhi(sa, sb);
    const int pl = int(lo & 0xFFFFFFu), ph = int((uint32_t(hi) << 8) | (lo >> 24));
    c0 = madw(int(d), pl, c0);
    c1 = madw(int(d), ph, c1);
}
// Pack 4 lattice values (16-bit lut entries: Il | Ih << 8) into slice words, all with prmt.
__device__ __forceinline__ void pack4(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3, uint32_t& lo, uint32_t& hi) {
    const uint32_t x01 = prmt(e0, e1, 0x5410), x23 = prmt(e2, e3, 0x5410);
    lo = prmt(x01, x23, 0x6420);
    hi = prmt(x01, x23, 0x7531);
}
// 32 codes of dense packing (the first W of 8 words hold the 4*W-byte group) -> 8 slice words per slice.
template <int W, int S>
__device__ __forceinline__ void decode_group(const uint32_t (&w)[8], const unsigned short* lut, uint32_t (&out)[S][8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t e[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int el = 4 * j + i;
            uint32_t c;
            if (W == 4) c = (w[el >> 3] >> (4 * (el & 7))) & 15;
            else if (W == 8) c = (w[el >> 2] >> (8 * (el & 3))) & 255;
            else { // W == 6: code el occupies bits 6*el .. 6*el+5 of the 192-bit group
                const int bit = 6 * el, wi = bit >> 5, off = bit & 31;
                c = off <= 26 ? (w[wi] >> off) & 63 : __funnelshift_r(w[wi], w[wi + 1], off) & 63;
            }
            e[i] = lut[c];
        }
        uint32_t lo, hi;
        pack4(e[0], e[1], e[2], e[3], lo, hi);
        out[0][j] = lo;
        if (S == 2) out[S - 1][j] = hi;
    }
}
// MF4 with a single int8 slice: three prmt per 4 codes from tables of the 8 magnitudes (no shared LUT).
struct Mf4Tab { uint32_t pl, ph, nl, nh; };
__device__ __forceinline__ Mf4Tab mf4_tab(const QU& q) {
    uint32_t p[8], n[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) { const int k = qu_mag(q, uint32_t(m)); p[m] = uint32_t(k) & 255; n[m] = uint32_t(-k) & 255; }
    return {p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24, p[4] | p[5] << 8 | p[6] << 16 | p[7] << 24,
            n[0] | n[1] << 8 | n[2] << 16 | n[3] << 24, n[4] | n[5] << 8 | n[6] << 16 | n[7] << 24};
}
__device__ __forceinline__ void decode_mf4_s1(const uint32_t (&w)[8], const Mf4Tab& t, uint32_t (&out)[1][8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t x = w[j >> 1] >> (16 * (j & 1));
        const uint32_t sel = x & 0x7777u;                      // magnitude nibbles, sign bit cleared
        const uint32_t P = prmt(t.pl, t.ph, sel), N = prmt(t.nl, t.nh, sel);
        out[0][j] = prmt(P, N, 0x3210u | ((x >> 1) & 0x4444u)); // sign bit selects the negated table
    }
}
// Runtime width variant (activations / tile loaders).
template <int S>
__device__ __forceinline__ void decode_group_rt(const uint32_t (&w)[8], int wbits, const unsigned short* lut, uint32_t (&out)[S][8]) {
    if (wbits == 4) decode_group<4, S>(w, lut, out);
    else if (wbits == 6) decode_group<6, S>(w, lut, out);
    else decode_group<8, S>(w, lut, out);
}
// One 32-element group: 128-bit loads (MF4: 1, MF8: 2); MF6 groups are 24 bytes -> 64-bit loads.
__device__ __forceinline__ void load_group_rt(const uint8_t* p, int wbits, uint32_t (&w)[8]) {
    if (wbits == 4) { uint4 v = ldg128(p); w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; w[4] = w[5] = w[6] = w[7] = 0; }
    else if (wbits == 8) {
        uint4 v = ldg128(p), u = ldg128(p + 16);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; w[4] = u.x; w[5] = u.y; w[6] = u.z; w[7] = u.w;
    } else {
        uint2 a0 = ldg64(p), a1 = ldg64(p + 8), a2 = ldg64(p + 16);
        w[0] = a0.x; w[1] = a0.y; w[2] = a1.x; w[3] = a1.y; w[4] = a2.x; w[5] = a2.y; w[6] = w[7] = 0;
    }
}
} // dev

// ---------------------------------------------------------------- split-K reduction
// Sums the exact int128 partials of every split and finishes the output (zero sign, rounding).
__global__ void k_reduce(const KArgs a, int nsplit) {
    const size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o >= size_t(a.M) * a.N) return;
    i128 v = 0;
    for (int s = 0; s < nsplit; ++s) v += a.ws[size_t(s) * a.M * a.N + o];
    const size_t m = o / a.N, n = o % a.N;
    dev::store_out(a, o, v, v == 0 && dev::zero_neg(a, m, n));
}

// ---------------------------------------------------------------- GEMV on NV vectors (dp4a path)
// One weight row per lane: a warp reads one contiguous 32 * gb bytes per group (tile layout), decodes its own
// row in registers and runs dp4a against the activation words, which sit in shared memory and are read by
// every lane at the same address (broadcast LDS.128). No cross-lane reduction exists: each lane owns its row.
// Loads run U groups ahead (register ping-pong). Activations are decoded once per block and segment to slice
// words [vector][slice][group][8 words]. Blocked: a lane sums nb = block / 32 groups in int32, then applies the
// block scale product (dev::block_apply). Grid: x = 128-row blocks, y = K splits (segments dealt round-robin,
// exact int128 partials reduced by k_reduce). Segment length <= KArgs::flush groups keeps int32 sums exact.
template <int W, int SA, int SB, bool BL, bool WD, int NV, int U>
__global__ void __launch_bounds__(128) k_gemv(const KArgs a, const GemvPlan pl) {
    constexpr int NACC = SA + SB - 1;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    int32_t* sSA = reinterpret_cast<int32_t*>(smem_raw);                   // 32
    int32_t* sSD = sSA + 32;                                               // 32
    unsigned short* lutA = reinterpret_cast<unsigned short*>(sSD + 32);    // 256
    unsigned short* lutB = lutA + 256;                                     // 256
    uint4* xs = reinterpret_cast<uint4*>(lutB + 256);                      // NV*SB*ngs*2
    int32_t* isx = reinterpret_cast<int32_t*>(xs + size_t(NV) * SB * pl.ngs * 2);   // NV*nbs
    const int t = threadIdx.x;
    for (int i = t; i < 256; i += 128) { lutA[i] = a.lutA[i]; lutB[i] = a.lutB[i]; }
    if (t < 32) { sSA[t] = a.qs.A[t]; sSD[t] = a.qs.D[t]; }
    dev::Mf4Tab tab4{};
    if constexpr (W == 4 && SA == 1) tab4 = dev::mf4_tab(a.qa);
    const uint32_t row = blockIdx.x * 128 + t;
    const uint32_t lrow = row < a.rowsPA ? row : 0;
    const uint32_t nb = BL ? (a.block >> 5) : 1;       // groups per block

    int32_t acc[NV][NACC];
    int64_t s64[NV], c0[NV], c1[NV];
    i128 big[NV];
#pragma unroll
    for (int n = 0; n < NV; ++n) {
        s64[n] = 0; c0[n] = 0; c1[n] = 0; big[n] = 0;
#pragma unroll
        for (int q = 0; q < NACC; ++q) acc[n][q] = 0;
    }
    uint32_t nfold = 0;
    const size_t gstep = size_t(32) * a.gbA;
    const uint32_t nseg = (a.ng + pl.ngs - 1) / pl.ngs;
    for (uint32_t seg = blockIdx.y; seg < nseg; seg += gridDim.y) {
        const uint32_t g0 = seg * pl.ngs, ngl = min(uint32_t(pl.ngs), a.ng - g0);
        __syncthreads();
        // activations -> shared: one thread per (vector, group), 128-bit loads
        for (uint32_t i = t; i < uint32_t(NV) * pl.ngs; i += 128) {
            const uint32_t n = i / pl.ngs, g = i % pl.ngs;
            uint32_t xo[SB][8];
            if (g < ngl && n < a.N) {
                uint32_t w[8];
                dev::load_group_rt(dev::gptr(a.b, n, g0 + g, a.ng, a.gbB), a.wb, w);
                dev::decode_group_rt<SB>(w, a.wb, lutB, xo);
            } else {
#pragma unroll
                for (int s = 0; s < SB; ++s)
#pragma unroll
                    for (int j = 0; j < 8; ++j) xo[s][j] = 0;
            }
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                xs[((n * SB + s) * pl.ngs + g) * 2] = make_uint4(xo[s][0], xo[s][1], xo[s][2], xo[s][3]);
                xs[((n * SB + s) * pl.ngs + g) * 2 + 1] = make_uint4(xo[s][4], xo[s][5], xo[s][6], xo[s][7]);
            }
        }
        if (BL) {
            for (uint32_t i = t; i < uint32_t(NV) * pl.nbs; i += 128) {
                const uint32_t n = i / pl.nbs, bb = i % pl.nbs, b = g0 / nb + bb;
                isx[i] = (n < a.N && b < a.nblk) ? dev::scale_lat(sSA, sSD, a.qs, a.bsc[dev::sidx(n, b, a.nblk)]) : 0;
            }
        }
        __syncthreads();

        const uint8_t* wp = dev::gptr(a.a, lrow, g0, a.ng, a.gbA);
        uint32_t bcnt = 0, bl = 0;
        auto load_batch = [&](uint32_t gi, uint32_t (&dst)[U][8]) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (gi + u < ngl) dev::load_group_rt(wp + size_t(gi + u) * gstep, W, dst[u]);
                else
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[u][i] = 0;
            }
        };
        // one 32-element group: decode own row, dp4a against the broadcast activation words
        auto process = [&](const uint32_t (&w)[8], uint32_t gl) {
            uint32_t aw[SA][8];
            if constexpr (W == 4 && SA == 1) dev::decode_mf4_s1(w, tab4, aw);
            else dev::decode_group<W, SA>(w, lutA, aw);
#pragma unroll
            for (int n = 0; n < NV; ++n) {
#pragma unroll
                for (int sb = 0; sb < SB; ++sb) {
                    const uint4 x0 = xs[((n * SB + sb) * pl.ngs + gl) * 2], x1 = xs[((n * SB + sb) * pl.ngs + gl) * 2 + 1];
                    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int sa = 0; sa < SA; ++sa)
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[n][sa + sb] = dev::dp4a(int(aw[sa][j]), int(xw[j]), acc[n][sa + sb]);
                }
            }
            if (BL && (++bcnt == nb || gl + 1 == ngl)) {   // block finished: apply the scale product exactly
                const int32_t sa_lat = dev::scale_lat(sSA, sSD, a.qs, a.as[dev::sidx(lrow, g0 / nb + bl, a.nblk)]);
#pragma unroll
                for (int n = 0; n < NV; ++n) {
                    int64_t d = acc[n][0];
                    if (NACC > 1) d += dev::sl64(acc[n][1], 7);
                    if (NACC > 2) d += dev::sl64(acc[n][2], 14);
                    dev::block_apply<WD>(d, sa_lat, isx[n * pl.nbs + bl], c0[n], c1[n], big[n]);
#pragma unroll
                    for (int q = 0; q < NACC; ++q) acc[n][q] = 0;
                }
                bcnt = 0; ++bl;
                if ((++nfold & 127) == 0) {
#pragma unroll
                    for (int n = 0; n < NV; ++n) { big[n] += dev::sl128(c1[n], 24) + i128(c0[n]); c0[n] = 0; c1[n] = 0; }
                }
            }
        };
        uint32_t bufA[U][8], bufB[U][8];
        load_batch(0, bufA);
        for (uint32_t gi = 0; gi < ngl; gi += 2 * U) {
            load_batch(gi + U, bufB);
#pragma unroll
            for (int u = 0; u < U; ++u) if (gi + u < ngl) process(bufA[u], gi + u);
            load_batch(gi + 2 * U, bufA);
#pragma unroll
            for (int u = 0; u < U; ++u) if (gi + U + u < ngl) process(bufB[u], gi + U + u);
        }
        if (!BL) {   // fold the int32 sums of this segment (segment length <= flush interval)
#pragma unroll
            for (int n = 0; n < NV; ++n) {
                int64_t d = acc[n][0];
                if (NACC > 1) d += dev::sl64(acc[n][1], 7);
                if (NACC > 2) d += dev::sl64(acc[n][2], 14);
                s64[n] += d;
#pragma unroll
                for (int q = 0; q < NACC; ++q) acc[n][q] = 0;
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NV; ++n) {
        i128 v = BL ? big[n] + dev::sl128(c1[n], 24) + i128(c0[n]) : i128(s64[n]);
        if (row < a.M && n < int(a.N)) dev::emit(a, blockIdx.y, row, uint32_t(n), v);
    }
}

// ---------------------------------------------------------------- K = 0: every output is +0
__global__ void __launch_bounds__(256) k_empty(const KArgs a) {
    const size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o < size_t(a.M) * a.N) dev::store_out(a, o, 0, false);
}
#endif // __CUDACC__

// ---------------------------------------------------------------- host
namespace detail {
// Slice table: byte 0 - Il = I & 127 (or int8 I for a single slice), byte 1 - Ih = I >> 7.
inline void make_lut(Format f, int slices, uint16_t* lut) {
    const QU& q = qu(f);
    for (int c = 0; c < 256; ++c) {
        if (c >= (1 << q.w)) { lut[c] = 0; continue; }
        int32_t I = qu_dec(q, uint32_t(c));
        lut[c] = slices == 1 ? uint16_t(I & 0xFF) : uint16_t((I & 127) | ((I >> 7) & 0xFF) << 8);
    }
}
inline int slices_of(Format f) { return qu(f).kmax <= 127 ? 1 : 2; }
// Largest |term| one MAC can add to an int32 slice accumulator; sets the flush interval (groups of 32 MACs):
// flush = 2^31 / (32 * max term), the int32 sums stay below 2^31 until the fold.
inline uint32_t flush_interval(Format fa, Format fb) {
    auto smax = [](Format f, int s) { const int k = qu(f).kmax; return slices_of(f) == 1 ? k : (s == 0 ? 127 : (k + 127) >> 7); };
    const int na = slices_of(fa), nb = slices_of(fb);
    int64_t worst = 1;
    for (int j = 0; j < na + nb - 1; ++j) {
        int64_t t = 0;
        for (int ia = 0; ia < na; ++ia) for (int ib = 0; ib < nb; ++ib) if (ia + ib == j) t += int64_t(smax(fa, ia)) * smax(fb, ib);
        worst = std::max(worst, t);
    }
    return uint32_t(std::max<int64_t>(1, 2147483647 / (32 * worst)));
}

inline KArgs make_args(const DeviceTensor& A, const DeviceTensor& B, const OutSpec& o) {
    if (A.cols != B.cols) throw std::invalid_argument("GEMM dimensions");
    if (A.block != B.block) throw std::invalid_argument("blocked operands must share the block size");
    if (A.cols > UINT32_MAX) throw std::length_error("K > 2^32-1");
    KArgs a{};
    a.a = A.data; a.b = B.data; a.as = A.bs; a.bsc = B.bs;
    a.qa = qu(A.format); a.qb = qu(B.format); a.qs = qu(scale_format);
    a.M = uint32_t(A.rows); a.N = uint32_t(B.rows); a.K = uint32_t(A.cols); a.Kp = uint32_t(A.kp);
    a.block = uint32_t(A.block); a.nblk = uint32_t(A.nblk);
    a.ng = uint32_t(A.ng); a.gbA = uint32_t(A.gb); a.gbB = uint32_t(B.gb); a.rowsPA = uint32_t(A.rows_pad); a.rowsPB = uint32_t(B.rows_pad);
    a.wa = A.width; a.wb = B.width;
    a.qacc = (A.scale - a.qa.h - (A.block ? scale_h : 0)) + (B.scale - a.qb.h - (B.block ? scale_h : 0));
    a.out_kind = o.kind; a.out = o.ptr; a.flags = o.flags;
    if (o.kind == 0) { a.qd = qu(o.dst); a.shift_out = a.qd.h - o.scale + 1; }
    make_lut(A.format, slices_of(A.format), a.lutA);
    make_lut(B.format, slices_of(B.format), a.lutB);
    a.flush = flush_interval(A.format, B.format);
    return a;
}
// dp4a path: both operands MF4/6/8; any K (rows are padded), blocks any multiple of 32.
inline bool narrow_ok(const DeviceTensor& A, const DeviceTensor& B) {
    return A.width <= 8 && B.width <= 8 && A.cols != 0;
}
// d_b = sum over a block of Ia*Ib needs a full int64 when it can exceed int32.
inline bool wide_d(const DeviceTensor& A, const DeviceTensor& B) {
    return A.block && double(qu(A.format).kmax) * qu(B.format).kmax * A.block > 2147483647.0;
}
inline int sm_count() {
    static int n = [] { int d = 0, v = 0; MF_CUDA_CHECK(cudaGetDevice(&d));
        MF_CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d)); return v; }();
    return n;
}
// Split-K workspace: exact int128 partials; grows on demand, reused between calls.
inline i128* workspace(size_t bytes) {
    static void* p = nullptr; static size_t cap = 0;
    if (bytes > cap) {
        if (p) { cudaDeviceSynchronize(); cudaFree(p); }
        MF_CUDA_CHECK(cudaMalloc(&p, bytes)); cap = bytes;
    }
    return static_cast<i128*>(p);
}
inline constexpr size_t kMaxWorkspace = size_t(512) << 20;
// Scratch for the decoded activations of the tile kernel; grows on demand like the workspace.
inline uint32_t* prep_buffer(size_t bytes) {
    static void* p = nullptr; static size_t cap = 0;
    if (bytes > cap) {
        if (p) { cudaDeviceSynchronize(); cudaFree(p); }
        MF_CUDA_CHECK(cudaMalloc(&p, bytes)); cap = bytes;
    }
    return static_cast<uint32_t*>(p);
}

// GEMV plan: segment length (groups), shared size, and the number of K splits that fills the GPU
// (>= 4 blocks of 128 rows per SM). Segment length is a multiple of the block and <= the int32 flush interval.
inline GemvPlan plan_gemv(const DeviceTensor& A, int nv, int sb, uint32_t flush) {
    GemvPlan p{};
    const size_t nb = A.block ? size_t(A.block) / 32 : 1;
    size_t ngs = (24576 / (size_t(nv) * sb * 32)) / nb * nb;
    ngs = std::max(ngs, nb);
    if (!A.block) ngs = std::min<size_t>(ngs, flush);
    const size_t rowblocks = (A.rows + 127) / 128;
    size_t want = (4 * size_t(sm_count()) + rowblocks - 1) / rowblocks;
    size_t maxs = std::max<size_t>(1, A.ng / std::max<size_t>(8, nb));
    size_t nsplit = std::max<size_t>(1, std::min(want, maxs));
    size_t per = (A.ng + nsplit - 1) / nsplit;
    per = (per + nb - 1) / nb * nb;
    ngs = std::min(ngs, per);
    const size_t nseg = (A.ng + ngs - 1) / ngs;
    p.nsplit = int(std::min(nsplit, nseg));
    p.ngs = int(ngs); p.nbs = A.block ? int(ngs / nb) : 1;
    p.smem = size_t(32 + 32) * 4 + 512 * 2 + size_t(nv) * sb * ngs * 32 + size_t(nv) * p.nbs * 4;
    return p;
}
// The GEMV kernel needs the x segments to fit shared memory (any block multiple of 32 works).
inline bool gemv_ok(const DeviceTensor& A, const DeviceTensor& B, int nv) {
    if (!narrow_ok(A, B) || B.rows > 8 || !A.rows || !B.rows) return false;
    return plan_gemv(A, nv, slices_of(B.format), flush_interval(A.format, B.format)).smem <= 46 * 1024;
}
} // detail

#ifdef __CUDACC__
namespace detail {
template <int W, int SA, int SB, bool BL, bool WD, int NV, int U>
inline void run_gemv(KArgs a, const DeviceTensor& A, cudaStream_t st) {
    GemvPlan pl = plan_gemv(A, NV, SB, a.flush);
    auto kern = k_gemv<W, SA, SB, BL, WD, NV, U>;
    MF_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(pl.smem)));
    const size_t outs = size_t(a.M) * a.N;
    if (size_t(pl.nsplit) * outs * 16 > kMaxWorkspace) pl.nsplit = 1;
    a.ws = pl.nsplit > 1 ? workspace(size_t(pl.nsplit) * outs * 16) : nullptr;
    dim3 grid(unsigned((A.rows + 127) / 128), unsigned(pl.nsplit));
    kern<<<grid, 128, pl.smem, st>>>(a, pl);
    MF_CUDA_CHECK(cudaGetLastError());
    if (pl.nsplit > 1) { k_reduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, pl.nsplit); MF_CUDA_CHECK(cudaGetLastError()); }
}
template <int W, int SA, bool BL, bool WD, int NV>
inline void run_gemv_sb(const KArgs& a, const DeviceTensor& A, const DeviceTensor& B, cudaStream_t st) {
    constexpr int U = W == 4 ? 4 : 2;
    if (slices_of(B.format) == 1) run_gemv<W, SA, 1, BL, WD, NV, U>(a, A, st);
    else run_gemv<W, SA, 2, BL, WD, NV, U>(a, A, st);
}
template <bool BL, bool WD, int NV>
inline void run_gemv_fmt(const KArgs& a, const DeviceTensor& A, const DeviceTensor& B, cudaStream_t st) {
    switch (A.width) {
    case 4: run_gemv_sb<4, 1, BL, WD, NV>(a, A, B, st); break;
    case 6: if (slices_of(A.format) == 1) run_gemv_sb<6, 1, BL, WD, NV>(a, A, B, st);
            else run_gemv_sb<6, 2, BL, WD, NV>(a, A, B, st); break;
    default: run_gemv_sb<8, 2, BL, WD, NV>(a, A, B, st);
    }
}
template <int NV>
inline void run_gemv_bl(const KArgs& a, const DeviceTensor& A, const DeviceTensor& B, cudaStream_t st) {
    if (!A.block) run_gemv_fmt<false, false, NV>(a, A, B, st);
    else if (wide_d(A, B)) run_gemv_fmt<true, true, NV>(a, A, B, st);
    else run_gemv_fmt<true, false, NV>(a, A, B, st);
}
inline void launch_empty(const KArgs& a, cudaStream_t st) {
    const size_t outs = size_t(a.M) * a.N;
    if (!outs) return;
    k_empty<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a);
    MF_CUDA_CHECK(cudaGetLastError());
}
// Up to 8 vectors on the narrow GEMV kernel; returns false when it does not apply.
inline bool launch_gemv_nv(const KArgs& a, const DeviceTensor& A, const DeviceTensor& B, cudaStream_t st) {
    const int nv = B.rows == 1 ? 1 : B.rows <= 4 ? 4 : 8;
    if (!gemv_ok(A, B, nv)) return false;
    if (nv == 1) run_gemv_bl<1>(a, A, B, st);
    else if (nv == 4) run_gemv_bl<4>(a, A, B, st);
    else run_gemv_bl<8>(a, A, B, st);
    return true;
}
} // detail

// Packs the M x N uint16 codes into the aligned Tensor layout: one thread per 8 elements of a row.
__global__ void k_pack_rows(const uint16_t* codes, size_t M, size_t N, int w, uint8_t* out, size_t row_bytes) {
    const size_t gpr = (N + 7) / 8, t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= M * gpr) return;
    const size_t r = t / gpr, g = t % gpr;
    uint8_t* dst = out + r * row_bytes + g * w;
    const uint16_t* src = codes + r * N + g * 8;
    if (w == 16) {
        for (int i = 0; i < 8; ++i) { const uint16_t c = g * 8 + i < N ? src[i] : 0; dst[2 * i] = uint8_t(c); dst[2 * i + 1] = uint8_t(c >> 8); }
        return;
    }
    uint64_t buf = 0;
    for (int i = 0; i < 8; ++i) buf |= uint64_t(g * 8 + i < N ? src[i] : 0) << (i * w);
    for (int b = 0; b < w; ++b) dst[b] = uint8_t(buf >> (8 * b));
}

namespace detail {
// Runs launch(OutSpec) into a temporary code buffer and returns the packed host Tensor with flags.
template <class Launch>
inline Tensor run_to_tensor(size_t M, size_t N, Format dst, int scale, cudaStream_t st, Launch launch) {
    Tensor y(M, N, dst, scale);
    const size_t n = M * N;
    if (!n) return y;
    uint16_t* codes = nullptr; uint8_t* packed = nullptr; unsigned* fl = nullptr;
    MF_CUDA_CHECK(cudaMalloc(&codes, n * 2)); MF_CUDA_CHECK(cudaMalloc(&packed, y.storage_bytes() + 64));
    MF_CUDA_CHECK(cudaMemsetAsync(packed, 0, y.storage_bytes() + 64, st));
    MF_CUDA_CHECK(cudaMalloc(&fl, 4)); MF_CUDA_CHECK(cudaMemsetAsync(fl, 0, 4, st));
    OutSpec o; o.kind = 0; o.dst = dst; o.scale = scale; o.ptr = codes; o.flags = fl;
    launch(o);
    const size_t threads = M * ((N + 7) / 8);
    k_pack_rows<<<unsigned((threads + 255) / 256), 256, 0, st>>>(codes, M, N, y.width(), packed, y.row_bytes());
    MF_CUDA_CHECK(cudaGetLastError());
    unsigned f = 0;
    MF_CUDA_CHECK(cudaMemcpyAsync(y.data(), packed, y.storage_bytes(), cudaMemcpyDeviceToHost, st));
    MF_CUDA_CHECK(cudaMemcpyAsync(&f, fl, 4, cudaMemcpyDeviceToHost, st));
    MF_CUDA_CHECK(cudaStreamSynchronize(st));
    cudaFree(codes); cudaFree(packed); cudaFree(fl);
    y.flags = f;
    return y;
}
template <class Launch>
inline std::vector<uint32_t> run_to_float(size_t n, Source s, cudaStream_t st, Launch launch, unsigned* flags) {
    std::vector<uint32_t> r(n);
    if (!n) return r;
    const size_t eb = s == Source::FP32 ? 4 : 2;
    void* d = nullptr; unsigned* fl = nullptr;
    MF_CUDA_CHECK(cudaMalloc(&d, n * eb)); MF_CUDA_CHECK(cudaMalloc(&fl, 4)); MF_CUDA_CHECK(cudaMemsetAsync(fl, 0, 4, st));
    OutSpec o; o.kind = s == Source::FP32 ? 1 : s == Source::FP16 ? 2 : 3; o.ptr = d; o.flags = fl;
    launch(o);
    std::vector<uint8_t> h(n * eb);
    unsigned f = 0;
    MF_CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * eb, cudaMemcpyDeviceToHost, st));
    MF_CUDA_CHECK(cudaMemcpyAsync(&f, fl, 4, cudaMemcpyDeviceToHost, st));
    MF_CUDA_CHECK(cudaStreamSynchronize(st));
    for (size_t i = 0; i < n; ++i) {
        if (eb == 4) std::memcpy(&r[i], h.data() + 4 * i, 4); else { uint16_t v; std::memcpy(&v, h.data() + 2 * i, 2); r[i] = v; }
    }
    cudaFree(d); cudaFree(fl);
    if (flags) *flags = f;
    return r;
}
} // detail

// ---------------------------------------------------------------- public GEMV interface
// x is a 1 x K tensor (N = 1) or N x K for a small batch (up to 8 uses the GEMV kernel).
// Returns false when the GEMV kernel does not apply; gemm_out (gemm.cuh) then picks another kernel.
inline bool gemv_try(const DeviceTensor& A, const DeviceTensor& X, const OutSpec& out, cudaStream_t st = 0) {
    KArgs a = detail::make_args(A, X, out);
    if (A.rows == 0 || X.rows == 0) return true;
    return detail::launch_gemv_nv(a, A, X, st);
}
#endif // __CUDACC__
} } // mf::cuda
#endif // MF_GEMV_CUH
