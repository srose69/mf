// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | CUDA: shared parts, GEMV (1..8 vectors), split-K reduction, K = 0 path
// Requires mf.hpp. Build: nvcc -ccbin g++-12 -arch=sm_61 -O3 -std=c++17 (Pascal
// and newer). Scratch belongs to a host thread, device and stream ID. Calls on
// different devices or streams do not share it; one host thread may switch
// devices. Scratch-using paths reject CUDA graph capture.
//
//   D = A * B^T,  A: M x K (weights), B: N x K (activations), D: M x N,
//   row-major. Accumulation is exact (integer), one rounding at the output.
//   Results are bit-identical to mf::ref::Gemm (alpha = 1, beta = 0) and
//   mf::ref::GemmFloat. Blocked operands (Tensor::Block() > 0): sum_b Isa*Isb
//   * (sum_k Ia*Ib) is computed in integers, nothing is dropped.
//
// Layout: DeviceTensor holds the weights in a private tile-interleaved layout
// (32 rows per tile; see DeviceTensor below), zero codes beyond cols so that K
// tails need no code, and the block scale rows padded to a multiple of 8
// uint16.
//
// Integer structure (see gemm.cuh for the large-GEMM mapping):
//   dp4a   MF4/6/8 x MF4/6/8: PTX dp4a.s32.s32 on the lattice integer I =
//   (-1)^S * (A[G] + J*D[G]).
//          kmax <= 127 (MF4-Q/U, MF6-U): the operand is one int8 slice, I
//          itself. wider (|I| <= 1184): two 7-bit slices I = Ih*128 + Il, Il in
//          [0,127]. Only the wide operand is sliced: 1, 2 or 4 dp4a per 4 MACs
//          for (narrow,narrow), (narrow,wide)/(wide,narrow), (wide,wide).
//          Slices of 4 consecutive elements are packed into one 32-bit word
//          with prmt; MF4 with one slice is decoded by three prmt from register
//          tables (no shared LUT).
//   int64  any MF16 operand: |I| < 2^17, products 32 x 32 -> 64 (mad.wide),
//   int64 sums, int128 beyond.
// Exact accumulators: int32 slice sums are folded into int64 before 2^31 /
// (MACs * max term) is reached (KArgs::flush); block sums use an exact (pl, ph)
// split of the scale product; split-K partials are exact int128 per output
// reduced by a second kernel (no float atomics). Only Q/U formats exist, and
// all of them run on the GPU.
#ifndef MF_CORE_GEMV_CUH_
#define MF_CORE_GEMV_CUH_
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <string>
#include <utility>

#include "mf/core/mf.hpp"

#ifndef MF_CUDA_CHECK
#define MF_CUDA_CHECK(x)                                                    \
  do {                                                                      \
    const cudaError_t e_ = (x);                                             \
    if (e_ != cudaSuccess)                                                  \
      throw std::runtime_error(std::string("CUDA: ") +                      \
                               cudaGetErrorString(e_) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));             \
  } while (0)
#endif

namespace mf::core::cuda {

namespace detail {
inline void FreeOnDevice(int device, void* first, void* second) noexcept {
  if (first == nullptr && second == nullptr) return;
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess) return;
  if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
  if (first != nullptr) cudaFree(first);
  if (second != nullptr) cudaFree(second);
  if (previous != device) cudaSetDevice(previous);
}
}  // namespace detail

// ---------------------------------------------------------------- device data
// Device layout (private to the CUDA code, built from the aligned host Tensor
// on upload):
//   weights / activations: 32-row tiles; tile t holds, for every 32-element
//   group g, the groups of its 32 rows back to back: byte offset ((t * ng + g)
//   * 32 + lane) * gb, gb = 4 * width bytes per group, ng = pcols / 32. A warp
//   loading group g of 32 consecutive rows reads one contiguous 32 * gb bytes
//   (fully coalesced). block scales: ((t * nblk + b) * 32 + lane) uint16, so 32
//   rows read 64 contiguous bytes per block.
// Rows are padded to a multiple of 32 with zero codes / zero scales.
struct DeviceTensor {
  uint8_t* data = nullptr;
  uint16_t* bs = nullptr;
  size_t rows = 0, cols = 0, kp = 0, ng = 0, gb = 0, rows_pad = 0, nblk = 0,
         nbytes = 0;  // kp = pcols
  Format format = Format::kMF8Q;
  int scale = 0, block = 0, width = 8;
  int device = -1;
  DeviceTensor() = default;
  explicit DeviceTensor(const Tensor& t)
      : rows(t.Rows()),
        cols(t.Cols()),
        kp(t.Pcols()),
        ng(t.Pcols() / 32),
        gb(4 * size_t(t.Width())),
        rows_pad((t.Rows() + 31) / 32 * 32),
        nblk(t.BlocksPerRow()),
        format(t.format()),
        scale(t.Scale()),
        block(t.Block()),
        width(t.Width()) {
    if (block && block % 32)
      throw std::invalid_argument("CUDA: block must be a multiple of 32");
    if (block > 16384) throw std::invalid_argument("CUDA: block > 16384");
    MF_CUDA_CHECK(cudaGetDevice(&device));
    nbytes = rows_pad * ng * gb;
    std::vector<uint8_t> h(nbytes + 64, 0);
    for (size_t r = 0; r < rows; ++r)
      for (size_t g = 0; g < ng; ++g)
        std::memcpy(h.data() + ((r / 32 * ng + g) * 32 + r % 32) * gb,
                    t.Row(r) + g * gb, gb);
    try {
      MF_CUDA_CHECK(cudaMalloc(&data, nbytes + 64));
      MF_CUDA_CHECK(
          cudaMemcpy(data, h.data(), nbytes + 64, cudaMemcpyHostToDevice));
      if (block && rows) {
        std::vector<uint16_t> sc(rows_pad / 32 * nblk * 32, 0);
        for (size_t r = 0; r < rows; ++r)
          for (size_t b = 0; b < nblk; ++b)
            sc[(r / 32 * nblk + b) * 32 + r % 32] = t.Bscale(r, b);
        MF_CUDA_CHECK(cudaMalloc(&bs, sc.size() * 2));
        MF_CUDA_CHECK(
            cudaMemcpy(bs, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
      }
    } catch (...) {
      detail::FreeOnDevice(device, data, bs);
      throw;
    }
  }
  DeviceTensor(const DeviceTensor&) = delete;
  DeviceTensor& operator=(const DeviceTensor&) = delete;
  DeviceTensor(DeviceTensor&& o) noexcept { *this = std::move(o); }
  DeviceTensor& operator=(DeviceTensor&& o) noexcept {
    std::swap(data, o.data);
    std::swap(bs, o.bs);
    std::swap(rows, o.rows);
    std::swap(cols, o.cols);
    std::swap(kp, o.kp);
    std::swap(ng, o.ng);
    std::swap(gb, o.gb);
    std::swap(rows_pad, o.rows_pad);
    std::swap(nblk, o.nblk);
    std::swap(nbytes, o.nbytes);
    std::swap(format, o.format);
    std::swap(scale, o.scale);
    std::swap(block, o.block);
    std::swap(width, o.width);
    std::swap(device, o.device);
    return *this;
  }
  ~DeviceTensor() { detail::FreeOnDevice(device, data, bs); }
};

// Output target. kind: 0 - MF codes (uint16 per element), 1 - float32, 2 -
// fp16, 3 - bf16, 4 - the exact sums (i128 per element, at the exponent of the
// dot).
struct OutSpec {
  int kind = 0;
  Format dst = Format::kMF8Q;  // for kind 0
  int scale = 0;               // output exponent for kind 0
  void* ptr = nullptr;         // device: M*N elements
  unsigned* flags = nullptr;   // device, OR of flags (OF/NX/UF); may be nullptr
};

// Kernel arguments (by value, < 4 KB).
struct KArgs {
  const uint8_t* a;
  const uint8_t* b;
  const uint16_t* as;
  const uint16_t* bsc;  // block scale codes or nullptr
  QU qa, qb, qd, qs;    // formats of A, B, output and MF16-U (block scales)
  uint16_t lutA[256],
      lutB[256];  // lattice slices: byte 0 - Il (or I), byte 1 - Ih
  uint32_t M, N, K, Kp, block, nblk;
  uint32_t ng, gbA, gbB, rowsPA,
      rowsPB;  // groups per row, bytes per group (A, B), padded rows (A, B)
  uint32_t flush,
      cps;  // int32 flush interval (groups/chunks), chunks per split (tile)
  int wa, wb, qacc, shift_out, out_kind;
  void* out;
  unsigned* flags;
  i128* ws;  // split-K partials [split][M*N] or nullptr
  const uint32_t*
      bp;  // B decoded to slice words [n][group][slice][8] (KGemm64)
  const uint32_t *ap,
      *bq;       // A / B prepared in tile layout (KGemmPp), see KPrep
  uint32_t nck;  // chunks of 2 groups
  const int32_t *sal,
      *sbl;  // block scale lattice ints [block][padded row] (KGemmPpb)
  uint32_t rows128A, rows128B;  // padded row counts of the prepared tiles
};
static_assert(sizeof(KArgs) < 4000, "kernel parameter limit");
struct GemvPlan {
  unsigned ngs, nbs;
  int nsplit;
  size_t smem;
};

// ---------------------------------------------------------------- device:
// shared functions
#ifdef __CUDACC__
// The dynamic shared memory of a launch (its size is the third launch
// parameter); every kernel below that uses it declares its tiles over it.
// CUDA dynamic shared memory.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
extern __shared__ __align__(16) unsigned char smem_raw[];
namespace dev {
__device__ __forceinline__ int Dp4a(int a, int b, int c) {
  int r;
  asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
               : "=r"(r)
               : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint32_t Prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// 32 x 32 -> 64 bit signed product; mad.wide adds a 64-bit accumulator.
__device__ __forceinline__ int64_t Mulw(int x, int y) {
  int64_t r;
  asm("mul.wide.s32 %0, %1, %2;" : "=l"(r) : "r"(x), "r"(y));
  return r;
}
__device__ __forceinline__ int64_t Madw(int x, int y, int64_t c) {
  int64_t r;
  asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(x), "r"(y), "l"(c));
  return r;
}
__device__ __forceinline__ uint4 Ldg128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 Ldg64(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}
// Element k of a row (dense little-endian packing, w <= 16 bits); the buffer
// has >= 3 bytes of slack.
__device__ __forceinline__ uint32_t GetCode(const uint8_t* row, size_t k,
                                            int w) {
  const size_t bit = k * size_t(w), j = bit >> 3;
  const uint32_t v = uint32_t(__ldg(row + j)) |
                     uint32_t(__ldg(row + j + 1)) << 8 |
                     uint32_t(__ldg(row + j + 2)) << 16;
  return (v >> (bit & 7)) & ((1u << w) - 1);
}
// Tile-interleaved addressing (see DeviceTensor): group g of a row, block scale
// index, element code.
__device__ __forceinline__ const uint8_t* Gptr(const uint8_t* base,
                                               uint32_t row, uint32_t g,
                                               uint32_t ng, uint32_t gb) {
  return base + ((size_t(row >> 5) * ng + g) * 32 + (row & 31)) * gb;
}
__device__ __forceinline__ uint32_t Sidx(uint32_t row, uint32_t b,
                                         uint32_t nblk) {
  return ((row >> 5) * nblk + b) * 32 + (row & 31);
}
__device__ __forceinline__ uint32_t ElemCode(const uint8_t* base, uint32_t row,
                                             uint32_t k, int w, uint32_t ng,
                                             uint32_t gb) {
  return GetCode(Gptr(base, row, k >> 5, ng, gb), k & 31, w);
}
__device__ __forceinline__ int32_t DecSh(const int32_t* tA, const int32_t* tD,
                                         int logR, uint32_t sign,
                                         uint32_t code) {
  const uint32_t m = code & (sign - 1), g = m >> logR,
                 j = m & ((1u << logR) - 1);
  const int32_t k = tA[g] + int32_t(j) * tD[g];
  return (code & sign) ? -k : k;
}
__device__ __forceinline__ u128 Mag128(i128 x) {
  return x < 0 ? u128(0) - u128(x) : u128(x);
}

// 64-bit key of |x| (same semantics as MakeKey, x < 2^64).
__device__ __forceinline__ Key MakeKey64(uint64_t x, int shift) {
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
// QuEncode with 32-bit arithmetic after the saturation test (twice <= 2 * kmax
// < 2^32): bit-identical results.
__device__ __forceinline__ Result QuEncodeFast(const QU& q, Key k, bool neg) {
  const uint32_t sgn = neg ? q.sign : 0u;
  const uint64_t kmax2 = 2ull * uint64_t(q.kmax);
  if (k.twice > kmax2 || (k.twice == kmax2 && k.sticky))
    return {sgn | (q.sign - 1), kOf | kNx};
  const uint32_t tw = uint32_t(k.twice);
  int lo = 0, hi = q.nG - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (2u * uint32_t(q.A[mid]) <= tw)
      lo = mid;
    else
      hi = mid - 1;
  }
  const uint32_t rem2 = tw - 2u * uint32_t(q.A[lo]),
                 d2 = 2u * uint32_t(q.D[lo]);
  const uint32_t j = rem2 / d2, r2 = rem2 - j * d2;
  const bool up =
      r2 > uint32_t(q.D[lo]) || (r2 == uint32_t(q.D[lo]) && k.sticky);
  const uint32_t mag = (uint32_t(lo) << q.logR) + j + (up ? 1u : 0u);
  const bool inexact = k.sticky || r2 != 0;
  return {sgn | mag, inexact ? (kNx | (mag ? 0u : unsigned(kUf))) : 0u};
}
// Store a result: sum is the exact sum, zneg is the sign of a zero sum.
__device__ __forceinline__ void StoreOut(const KArgs& a, size_t idx, i128 sum,
                                         bool zneg) {
  if (a.out_kind == 4) {  // the exact sums, for an output with a block scale
    reinterpret_cast<i128*>(a.out)[idx] = sum;
    return;
  }
  const bool neg = sum < 0 || (sum == 0 && zneg);
  Result r{};
  if (a.out_kind == 0) {
    if (sum == 0)
      r = Result{neg ? a.qd.sign : 0u, 0u};
    else {
      const int sh = a.qacc + a.shift_out;
      const int64_t s64 = int64_t(sum);
      const Key key =
          i128(s64) == sum
              ? MakeKey64(s64 < 0 ? 0ull - uint64_t(s64) : uint64_t(s64), sh)
              : MakeKey(Mag128(sum), sh);
      r = QuEncodeFast(a.qd, key, neg);
    }
    reinterpret_cast<uint16_t*>(a.out)[idx] = uint16_t(r.code);
  } else {
    const Source s = a.out_kind == 1   ? Source::kFP32
                     : a.out_kind == 2 ? Source::kFP16
                                       : Source::kBF16;
    r = OutFloat(Mag128(sum), neg, a.qacc, s);
    if (a.out_kind == 1)
      reinterpret_cast<uint32_t*>(a.out)[idx] = r.code;
    else
      reinterpret_cast<uint16_t*>(a.out)[idx] = uint16_t(r.code);
  }
  if (r.flags && a.flags) atomicOr(a.flags, r.flags);
}
// -0 for a zero sum: all K products are zero and each is negative (as
// ref::FastMinusZero).
__device__ bool ZeroNeg(const KArgs& a, size_t m, size_t n) {
  if (!a.K) return false;
  const uint32_t sa = 1u << (a.wa - 1), sb = 1u << (a.wb - 1);
  for (size_t k = 0; k < a.K; ++k) {
    const uint32_t ca = ElemCode(a.a, uint32_t(m), uint32_t(k), a.wa, a.ng,
                                 a.gbA),
                   cb = ElemCode(a.b, uint32_t(n), uint32_t(k), a.wb, a.ng,
                                 a.gbB);
    if ((ca & (sa - 1)) && (cb & (sb - 1))) return false;
    uint32_t s = ((ca >> (a.wa - 1)) ^ (cb >> (a.wb - 1))) & 1;
    if (a.block)
      s ^= ((a.as[Sidx(uint32_t(m), uint32_t(k) / a.block, a.nblk)] ^
             a.bsc[Sidx(uint32_t(n), uint32_t(k) / a.block, a.nblk)]) >>
            15) &
           1;
    if (!s) return false;
  }
  return true;
}
// Final value of output (m, n): direct store, or a split-K partial into the
// workspace.
__device__ __forceinline__ void Emit(const KArgs& a, uint32_t split, size_t m,
                                     size_t n, i128 v) {
  if (a.ws)
    a.ws[size_t(split) * a.M * a.N + m * a.N + n] = v;
  else
    StoreOut(a, m * a.N + n, v, v == 0 && ZeroNeg(a, m, n));
}
__device__ __forceinline__ i128 WarpSum(i128 v) {  // result in every lane
  for (int off = 16; off; off >>= 1) {
    unsigned long long lo = (unsigned long long)v,
                       hi = (unsigned long long)(v >> 64);
    lo = __shfl_xor_sync(0xffffffffu, lo, off);
    hi = __shfl_xor_sync(0xffffffffu, hi, off);
    v += i128((u128(hi) << 64) | lo);
  }
  return v;
}
// Signed lattice integer of a block scale from an MF16-U code.
__device__ __forceinline__ int32_t ScaleLat(const int32_t* tA,
                                            const int32_t* tD, const QU& qs,
                                            uint32_t code) {
  return DecSh(tA, tD, qs.logR, qs.sign, code);
}
// Left shifts of signed values (the shift is unsigned, the result wraps like
// the hardware shift).
__device__ __forceinline__ int64_t Sl64(int64_t v, int n) {
  return int64_t(uint64_t(v) << n);
}
// The value of an accumulator of NACC int32 slices: a[0] + 2^7 a[1] + 2^14
// a[2].
template <int kNacc>
__device__ __forceinline__ int64_t SliceSum(const int32_t* a) {
  if constexpr (kNacc == 1)
    return a[0];
  else if constexpr (kNacc == 2)
    return a[0] + Sl64(a[1], 7);
  else
    return a[0] + Sl64(a[1], 7) + Sl64(a[2], 14);
}
__device__ __forceinline__ i128 Sl128(i128 v, int n) {
  return i128(u128(v) << n);
}
// Block contribution d * P, P = sa * sb (signed, |P| < 2^32), added exactly.
//   !WD: d fits int32; P = ph * 2^24 + pl with pl in [0, 2^24): two 32 x 32 ->
//   64 products into (c0, c1). WD : d is a full int64 (very long blocks); the
//   product goes straight to int128.
template <bool kWd>
__device__ __forceinline__ void BlockApply(int64_t d, int sa, int sb,
                                           int64_t& c0, int64_t& c1,
                                           i128& big) {
  if (kWd) {
    big += i128(d) * Mulw(sa, sb);
    return;
  }
  const uint32_t lo =
      uint32_t(sa) * uint32_t(sb);  // the low 32 bits of the signed product
  const int hi = __mulhi(sa, sb);
  const int pl = int(lo & 0xFFFFFFu),
            ph = int((uint32_t(hi) << 8) | (lo >> 24));
  c0 = Madw(int(d), pl, c0);
  c1 = Madw(int(d), ph, c1);
}
// Pack 4 lattice values (16-bit lut entries: Il | Ih << 8) into slice words,
// all with prmt.
__device__ __forceinline__ void Pack4(uint32_t e0, uint32_t e1, uint32_t e2,
                                      uint32_t e3, uint32_t& lo, uint32_t& hi) {
  const uint32_t x01 = Prmt(e0, e1, 0x5410), x23 = Prmt(e2, e3, 0x5410);
  lo = Prmt(x01, x23, 0x6420);
  hi = Prmt(x01, x23, 0x7531);
}
// 32 codes of dense packing (the first W of 8 words hold the 4*W-byte group) ->
// 8 slice words per slice.
template <int kW, int kS>
__device__ __forceinline__ void DecodeGroup(const uint32_t (&w)[8],
                                            const unsigned short* lut,
                                            uint32_t (&out)[kS][8]) {
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    uint32_t e[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned el = 4 * j + i;
      uint32_t c;
      if (kW == 4)
        c = (w[el >> 3] >> (4 * (el & 7))) & 15;
      else if (kW == 8)
        c = (w[el >> 2] >> (8 * (el & 3))) & 255;
      else {  // W == 6: code el occupies bits 6*el .. 6*el+5 of the 192-bit
              // group
        const unsigned bit = 6 * el, wi = bit >> 5, off = bit & 31;
        c = off <= 26 ? (w[wi] >> off) & 63
                      : __funnelshift_r(w[wi], w[wi + 1], off) & 63;
      }
      e[i] = lut[c];
    }
    uint32_t lo, hi;
    Pack4(e[0], e[1], e[2], e[3], lo, hi);
    out[0][j] = lo;
    if (kS == 2) out[kS - 1][j] = hi;
  }
}
// MF4 with a single int8 slice: three prmt per 4 codes from tables of the 8
// magnitudes (no shared LUT).
struct Mf4Tab {
  uint32_t pl, ph, nl, nh;
};
__device__ __forceinline__ Mf4Tab MakeMf4Tab(const QU& q) {
  uint32_t p[8], n[8];
#pragma unroll
  for (unsigned m = 0; m < 8; ++m) {
    const int k = QuMag(q, uint32_t(m));
    p[m] = uint32_t(k) & 255;
    n[m] = uint32_t(-k) & 255;
  }
  return {p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24,
          p[4] | p[5] << 8 | p[6] << 16 | p[7] << 24,
          n[0] | n[1] << 8 | n[2] << 16 | n[3] << 24,
          n[4] | n[5] << 8 | n[6] << 16 | n[7] << 24};
}
__device__ __forceinline__ void DecodeMf4S1(const uint32_t (&w)[8],
                                            const Mf4Tab& t,
                                            uint32_t (&out)[1][8]) {
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const uint32_t x = w[j >> 1] >> (16 * (j & 1));
    const uint32_t sel = x & 0x7777u;  // magnitude nibbles, sign bit cleared
    const uint32_t P = Prmt(t.pl, t.ph, sel), N = Prmt(t.nl, t.nh, sel);
    out[0][j] = Prmt(
        P, N,
        0x3210u | ((x >> 1) & 0x4444u));  // sign bit selects the negated table
  }
}
// Runtime width variant (activations / tile loaders).
template <int kS>
__device__ __forceinline__ void DecodeGroupRt(const uint32_t (&w)[8], int wbits,
                                              const unsigned short* lut,
                                              uint32_t (&out)[kS][8]) {
  if (wbits == 4)
    DecodeGroup<4, kS>(w, lut, out);
  else if (wbits == 6)
    DecodeGroup<6, kS>(w, lut, out);
  else
    DecodeGroup<8, kS>(w, lut, out);
}
// One 32-element group: 128-bit loads (MF4: 1, MF8: 2); MF6 groups are 24 bytes
// -> 64-bit loads.
__device__ __forceinline__ void LoadGroupRt(const uint8_t* p, int wbits,
                                            uint32_t (&w)[8]) {
  if (wbits == 4) {
    const uint4 v = Ldg128(p);
    w[0] = v.x;
    w[1] = v.y;
    w[2] = v.z;
    w[3] = v.w;
    w[4] = w[5] = w[6] = w[7] = 0;
  } else if (wbits == 8) {
    const uint4 v = Ldg128(p), u = Ldg128(p + 16);
    w[0] = v.x;
    w[1] = v.y;
    w[2] = v.z;
    w[3] = v.w;
    w[4] = u.x;
    w[5] = u.y;
    w[6] = u.z;
    w[7] = u.w;
  } else {
    const uint2 a0 = Ldg64(p), a1 = Ldg64(p + 8), a2 = Ldg64(p + 16);
    w[0] = a0.x;
    w[1] = a0.y;
    w[2] = a1.x;
    w[3] = a1.y;
    w[4] = a2.x;
    w[5] = a2.y;
    w[6] = w[7] = 0;
  }
}
}  // namespace dev

// ---------------------------------------------------------------- split-K
// reduction Sums the exact int128 partials of every split and finishes the
// output (zero sign, rounding).
__global__ void KReduce(const KArgs a, int nsplit) {
  const size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (o >= size_t(a.M) * a.N) return;
  i128 v = 0;
  for (int s = 0; s < nsplit; ++s) v += a.ws[size_t(s) * a.M * a.N + o];
  const size_t m = o / a.N, n = o % a.N;
  dev::StoreOut(a, o, v, v == 0 && dev::ZeroNeg(a, m, n));
}

// ---------------------------------------------------------------- GEMV on NV
// vectors (dp4a path) One weight row per lane: a warp reads one contiguous 32 *
// gb bytes per group (tile layout), decodes its own row in registers and runs
// dp4a against the activation words, which sit in shared memory and are read by
// every lane at the same address (broadcast LDS.128). No cross-lane reduction
// exists: each lane owns its row. Loads run U groups ahead (register
// ping-pong). Activations are decoded once per block and segment to slice words
// [vector][slice][group][8 words]. Blocked: a lane sums nb = block / 32 groups
// in int32, then applies the block scale product (dev::BlockApply). Grid: x =
// 128-row blocks, y = K splits (segments dealt round-robin, exact int128
// partials reduced by KReduce). Segment length <= KArgs::flush groups keeps
// int32 sums exact.
template <int kW, int kSa, int kSb, bool kBl, bool kWd, int kNv, int kU>
__global__ void __launch_bounds__(128) KGemv(const KArgs a, const GemvPlan pl) {
  constexpr int kNacc = kSa + kSb - 1;
  int32_t* sSA = reinterpret_cast<int32_t*>(smem_raw);                 // 32
  int32_t* sSD = sSA + 32;                                             // 32
  unsigned short* lutA = reinterpret_cast<unsigned short*>(sSD + 32);  // 256
  unsigned short* lutB = lutA + 256;                                   // 256
  uint4* xs = reinterpret_cast<uint4*>(lutB + 256);  // NV*SB*ngs*2
  int32_t* isx = reinterpret_cast<int32_t*>(xs + size_t(kNv) * kSb * pl.ngs *
                                                     2);  // NV*nbs
  const unsigned t = threadIdx.x;
  for (unsigned i = t; i < 256; i += 128) {
    lutA[i] = a.lutA[i];
    lutB[i] = a.lutB[i];
  }
  if (t < 32) {
    sSA[t] = a.qs.A[t];
    sSD[t] = a.qs.D[t];
  }
  const dev::Mf4Tab tab4 =
      kW == 4 && kSa == 1 ? dev::MakeMf4Tab(a.qa) : dev::Mf4Tab{};
  const uint32_t row = blockIdx.x * 128 + t;
  const uint32_t lrow = row < a.rowsPA ? row : 0;
  const uint32_t nb = kBl ? (a.block >> 5) : 1;  // groups per block

  int32_t acc[kNv][kNacc];
  int64_t s64[kNv], c0[kNv], c1[kNv];
  i128 big[kNv];
#pragma unroll
  for (unsigned n = 0; n < kNv; ++n) {
    s64[n] = 0;
    c0[n] = 0;
    c1[n] = 0;
    big[n] = 0;
#pragma unroll
    for (unsigned q = 0; q < kNacc; ++q) acc[n][q] = 0;
  }
  uint32_t nfold = 0;
  const size_t gstep = size_t(32) * a.gbA;
  const uint32_t nseg = (a.ng + pl.ngs - 1) / pl.ngs;
  for (uint32_t seg = blockIdx.y; seg < nseg; seg += gridDim.y) {
    const uint32_t g0 = seg * pl.ngs, ngl = min(uint32_t(pl.ngs), a.ng - g0);
    __syncthreads();
    // activations -> shared: one thread per (vector, group), 128-bit loads
    for (uint32_t i = t; i < uint32_t(kNv) * pl.ngs; i += 128) {
      const uint32_t n = i / pl.ngs, g = i % pl.ngs;
      uint32_t xo[kSb][8];
      if (g < ngl && n < a.N) {
        uint32_t w[8];
        dev::LoadGroupRt(dev::Gptr(a.b, n, g0 + g, a.ng, a.gbB), a.wb, w);
        dev::DecodeGroupRt<kSb>(w, a.wb, lutB, xo);
      } else {
#pragma unroll
        for (unsigned s = 0; s < kSb; ++s)
#pragma unroll
          for (unsigned j = 0; j < 8; ++j) xo[s][j] = 0;
      }
#pragma unroll
      for (unsigned s = 0; s < kSb; ++s) {
        const size_t xi =
            ((size_t(n) * kSb + size_t(s)) * size_t(pl.ngs) + size_t(g)) * 2;
        xs[xi] = make_uint4(xo[s][0], xo[s][1], xo[s][2], xo[s][3]);
        xs[xi + 1] = make_uint4(xo[s][4], xo[s][5], xo[s][6], xo[s][7]);
      }
    }
    if (kBl) {
      for (uint32_t i = t; i < uint32_t(kNv) * pl.nbs; i += 128) {
        const uint32_t n = i / pl.nbs, bb = i % pl.nbs, b = g0 / nb + bb;
        isx[i] =
            (n < a.N && b < a.nblk)
                ? dev::ScaleLat(sSA, sSD, a.qs, a.bsc[dev::Sidx(n, b, a.nblk)])
                : 0;
      }
    }
    __syncthreads();

    const uint8_t* wp = dev::Gptr(a.a, lrow, g0, a.ng, a.gbA);
    uint32_t bcnt = 0, bl = 0;
    auto load_batch = [&](uint32_t gi, uint32_t(&dst)[kU][8]) {
#pragma unroll
      for (unsigned u = 0; u < kU; ++u) {
        if (gi + u < ngl)
          dev::LoadGroupRt(wp + size_t(gi + u) * gstep, kW, dst[u]);
        else
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) dst[u][i] = 0;
      }
    };
    // one 32-element group: decode own row, dp4a against the broadcast
    // activation words
    auto process = [&](const uint32_t(&w)[8], uint32_t gl) {
      uint32_t aw[kSa][8];
      if constexpr (kW == 4 && kSa == 1)
        dev::DecodeMf4S1(w, tab4, aw);
      else
        dev::DecodeGroup<kW, kSa>(w, lutA, aw);
#pragma unroll
      for (unsigned n = 0; n < kNv; ++n) {
#pragma unroll
        for (int sb = 0; sb < kSb; ++sb) {
          const size_t xi =
              ((size_t(n) * kSb + size_t(sb)) * size_t(pl.ngs) + size_t(gl)) *
              2;
          const uint4 x0 = xs[xi], x1 = xs[xi + 1];
          const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w,
                                  x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int sa = 0; sa < kSa; ++sa)
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
              acc[n][sa + sb] =
                  dev::Dp4a(int(aw[sa][j]), int(xw[j]), acc[n][sa + sb]);
        }
      }
      if (kBl &&
          (++bcnt == nb ||
           gl + 1 == ngl)) {  // block finished: apply the scale product exactly
        const int32_t sa_lat = dev::ScaleLat(
            sSA, sSD, a.qs, a.as[dev::Sidx(lrow, g0 / nb + bl, a.nblk)]);
#pragma unroll
        for (unsigned n = 0; n < kNv; ++n) {
          const int64_t d = dev::SliceSum<kNacc>(acc[n]);
          dev::BlockApply<kWd>(d, sa_lat, isx[n * pl.nbs + bl], c0[n], c1[n],
                               big[n]);
#pragma unroll
          for (unsigned q = 0; q < kNacc; ++q) acc[n][q] = 0;
        }
        bcnt = 0;
        ++bl;
        if ((++nfold & 127) == 0) {
#pragma unroll
          for (unsigned n = 0; n < kNv; ++n) {
            big[n] += dev::Sl128(c1[n], 24) + i128(c0[n]);
            c0[n] = 0;
            c1[n] = 0;
          }
        }
      }
    };
    uint32_t bufA[kU][8], bufB[kU][8];
    load_batch(0, bufA);
    for (uint32_t gi = 0; gi < ngl; gi += 2 * kU) {
      load_batch(gi + kU, bufB);
#pragma unroll
      for (unsigned u = 0; u < kU; ++u)
        if (gi + u < ngl) process(bufA[u], gi + u);
      load_batch(gi + 2 * kU, bufA);
#pragma unroll
      for (unsigned u = 0; u < kU; ++u)
        if (gi + kU + u < ngl) process(bufB[u], gi + kU + u);
    }
    if (!kBl) {  // fold the int32 sums of this segment (segment length <= flush
                 // interval)
#pragma unroll
      for (unsigned n = 0; n < kNv; ++n) {
        const int64_t d = dev::SliceSum<kNacc>(acc[n]);
        s64[n] += d;
#pragma unroll
        for (unsigned q = 0; q < kNacc; ++q) acc[n][q] = 0;
      }
    }
  }
#pragma unroll
  for (unsigned n = 0; n < kNv; ++n) {
    const i128 v =
        kBl ? big[n] + dev::Sl128(c1[n], 24) + i128(c0[n]) : i128(s64[n]);
    if (row < a.M && n < a.N) dev::Emit(a, blockIdx.y, row, n, v);
  }
}

// ---------------------------------------------------------------- K = 0: every
// output is +0
__global__ void __launch_bounds__(256) KEmpty(const KArgs a) {
  const size_t o = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (o < size_t(a.M) * a.N) dev::StoreOut(a, o, 0, false);
}
#endif  // __CUDACC__

// ---------------------------------------------------------------- host
namespace detail {
// Slice table: byte 0 - Il = I & 127 (or int8 I for a single slice), byte 1 -
// Ih = I >> 7.
inline void MakeLut(Format f, int slices, uint16_t* lut) {
  const QU& q = Qu(f);
  for (unsigned c = 0; c < 256; ++c) {
    if (c >= (1 << q.w)) {
      lut[c] = 0;
      continue;
    }
    const int32_t I = QuDec(q, uint32_t(c));
    lut[c] = slices == 1 ? uint16_t(I & 0xFF)
                         : uint16_t((I & 127) | ((I >> 7) & 0xFF) << 8);
  }
}
inline int SlicesOf(Format f) { return Qu(f).kmax <= 127 ? 1 : 2; }
// Largest |term| one MAC can add to an int32 slice accumulator; sets the flush
// interval (groups of 32 MACs): flush = 2^31 / (32 * max term), the int32 sums
// stay below 2^31 until the fold.
inline uint32_t FlushInterval(Format fa, Format fb) {
  auto smax = [](Format f, int s) {
    const int k = Qu(f).kmax;
    return SlicesOf(f) == 1 ? k : (s == 0 ? 127 : (k + 127) >> 7);
  };
  const int na = SlicesOf(fa), nb = SlicesOf(fb);
  int64_t worst = 1;
  for (int j = 0; j < na + nb - 1; ++j) {
    int64_t t = 0;
    for (int ia = 0; ia < na; ++ia)
      for (int ib = 0; ib < nb; ++ib)
        if (ia + ib == j) t += int64_t(smax(fa, ia)) * smax(fb, ib);
    worst = std::max(worst, t);
  }
  return uint32_t(std::max<int64_t>(1, 2147483647 / (32 * worst)));
}

inline KArgs MakeArgs(const DeviceTensor& A, const DeviceTensor& B,
                      const OutSpec& o) {
  if (A.cols != B.cols) throw std::invalid_argument("GEMM dimensions");
  if (A.block != B.block)
    throw std::invalid_argument("blocked operands must share the block size");
  if (A.cols > UINT32_MAX) throw std::length_error("K > 2^32-1");
  if (A.rows != 0 && B.rows != 0 && A.cols != 0) {
    int device = 0;
    MF_CUDA_CHECK(cudaGetDevice(&device));
    if (A.device != device || B.device != device)
      throw std::invalid_argument(
          "CUDA GEMM operands must be on the current device");
  }
  KArgs a{};
  a.a = A.data;
  a.b = B.data;
  a.as = A.bs;
  a.bsc = B.bs;
  a.qa = Qu(A.format);
  a.qb = Qu(B.format);
  a.qs = Qu(kScaleFormat);
  a.M = uint32_t(A.rows);
  a.N = uint32_t(B.rows);
  a.K = uint32_t(A.cols);
  a.Kp = uint32_t(A.kp);
  a.block = uint32_t(A.block);
  a.nblk = uint32_t(A.nblk);
  a.ng = uint32_t(A.ng);
  a.gbA = uint32_t(A.gb);
  a.gbB = uint32_t(B.gb);
  a.rowsPA = uint32_t(A.rows_pad);
  a.rowsPB = uint32_t(B.rows_pad);
  a.wa = A.width;
  a.wb = B.width;
  a.qacc = (A.scale - a.qa.h - (A.block ? kScaleH : 0)) +
           (B.scale - a.qb.h - (B.block ? kScaleH : 0));
  a.out_kind = o.kind;
  a.out = o.ptr;
  a.flags = o.flags;
  if (o.kind == 0) {
    a.qd = Qu(o.dst);
    a.shift_out = a.qd.h - o.scale + 1;
  }
  MakeLut(A.format, SlicesOf(A.format), a.lutA);
  MakeLut(B.format, SlicesOf(B.format), a.lutB);
  a.flush = FlushInterval(A.format, B.format);
  return a;
}
// dp4a path: both operands MF4/6/8; any K (rows are padded), blocks any
// multiple of 32.
inline bool NarrowOk(const DeviceTensor& A, const DeviceTensor& B) {
  return A.width <= 8 && B.width <= 8 && A.cols != 0;
}
// d_b = sum over a block of Ia*Ib needs a full int64 when it can exceed int32.
inline bool WideD(const DeviceTensor& A, const DeviceTensor& B) {
  return A.block &&
         double(Qu(A.format).kmax) * Qu(B.format).kmax * A.block > 2147483647.0;
}
// Raises the dynamic shared memory limit of a kernel on the current device to
// at least `bytes` before its launch. The limit is a property of the kernel,
// shared by every host thread: it only grows, so a concurrent launch of another
// thread with less shared memory stays valid.
inline void AllowSmem(const void* kern, size_t bytes) {
  static std::mutex m;
  static std::map<std::pair<int, const void*>, size_t> cap;
  int dev = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  const std::lock_guard<std::mutex> lock(m);
  size_t& c = cap[{dev, kern}];
  if (bytes > c) {
    MF_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    c = bytes;
  }
}
// Returns the multiprocessors of the current device (the launches of a host
// thread may move between devices).
inline int SmCount() {
  int d = 0, v = 0;
  MF_CUDA_CHECK(cudaGetDevice(&d));
  MF_CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
  return v;
}
inline constexpr size_t kMaxWorkspace = size_t(512) << 20;
struct ScratchBuffer {
  void* data = nullptr;
  size_t capacity = 0;

  void Release() {
    if (data == nullptr) return;
    MF_CUDA_CHECK(cudaFree(data));
    data = nullptr;
    capacity = 0;
  }
  void* Reserve(size_t bytes) {
    if (bytes > capacity) {
      Release();
      MF_CUDA_CHECK(cudaMalloc(&data, bytes));
      capacity = bytes;
    }
    return data;
  }
};

struct StreamScratch {
  int device;
  ScratchBuffer sums, prepared;
  explicit StreamScratch(int d) : device(d) {}
  StreamScratch(const StreamScratch&) = delete;
  StreamScratch& operator=(const StreamScratch&) = delete;
  StreamScratch(StreamScratch&&) = delete;
  StreamScratch& operator=(StreamScratch&&) = delete;
  ~StreamScratch() { FreeOnDevice(device, sums.data, prepared.data); }
};

inline auto& ScratchCache() {
  thread_local std::map<std::pair<int, unsigned long long>, StreamScratch>
      cache;
  return cache;
}

// The stream ID also distinguishes a fresh stream whose handle was reused
// while the previous stream still has pending work.
inline StreamScratch& ScratchFor(cudaStream_t stream) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  MF_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error(
        "CUDA MF core scratch cannot be captured in a graph");
  int device = 0;
  unsigned long long id = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  MF_CUDA_CHECK(cudaStreamGetId(stream, &id));
  return ScratchCache()
      .try_emplace(std::pair{device, id}, device)
      .first->second;
}

inline i128* Workspace(size_t bytes, cudaStream_t stream) {
  return static_cast<i128*>(ScratchFor(stream).sums.Reserve(bytes));
}
inline uint32_t* PrepBuffer(size_t bytes, cudaStream_t stream) {
  return static_cast<uint32_t*>(ScratchFor(stream).prepared.Reserve(bytes));
}

// GEMV plan: segment length (groups), shared size, and the number of K splits
// that fills the GPU
// (>= 4 blocks of 128 rows per SM). Segment length is a multiple of the block
// and <= the int32 flush interval.
inline GemvPlan PlanGemv(const DeviceTensor& A, int nv, int sb,
                         uint32_t flush) {
  GemvPlan p{};
  const size_t nb = A.block ? size_t(A.block) / 32 : 1;
  size_t ngs = (24576 / (size_t(nv) * size_t(sb) * 32)) / nb * nb;
  ngs = std::max(ngs, nb);
  if (!A.block) ngs = std::min<size_t>(ngs, flush);
  const size_t rowblocks = (A.rows + 127) / 128;
  const size_t want = (4 * size_t(SmCount()) + rowblocks - 1) / rowblocks;
  const size_t maxs = std::max<size_t>(1, A.ng / std::max<size_t>(8, nb));
  const size_t nsplit = std::max<size_t>(1, std::min(want, maxs));
  size_t per = (A.ng + nsplit - 1) / nsplit;
  per = (per + nb - 1) / nb * nb;
  ngs = std::min(ngs, per);
  const size_t nseg = (A.ng + ngs - 1) / ngs;
  p.nsplit = int(std::min(nsplit, nseg));
  p.ngs = unsigned(ngs);
  p.nbs = A.block ? unsigned(ngs / nb) : 1;
  p.smem = size_t(32 + 32) * 4 + size_t(512) * 2 +
           size_t(nv) * size_t(sb) * ngs * 32 + size_t(nv) * size_t(p.nbs) * 4;
  return p;
}
// The GEMV kernel needs the x segments to fit shared memory (any block multiple
// of 32 works).
inline bool GemvOk(const DeviceTensor& A, const DeviceTensor& B, int nv) {
  if (!NarrowOk(A, B) || B.rows > 8 || !A.rows || !B.rows) return false;
  return PlanGemv(A, nv, SlicesOf(B.format), FlushInterval(A.format, B.format))
             .smem <= size_t(46) * 1024;
}
}  // namespace detail

// Releases the scratch on the current device for this host thread, including
// entries for streams that have been destroyed. CUDA may wait for pending work.
inline void TrimScratch() {
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  auto& cache = detail::ScratchCache();
  auto entry = cache.lower_bound({device, 0});
  while (entry != cache.end() && entry->first.first == device) {
    entry->second.sums.Release();
    entry->second.prepared.Release();
    entry = cache.erase(entry);
  }
}

#ifdef __CUDACC__
namespace detail {
template <int kW, int kSa, int kSb, bool kBl, bool kWd, int kNv, int kU>
inline void RunGemv(KArgs a, const DeviceTensor& A, cudaStream_t st) {
  GemvPlan pl = PlanGemv(A, kNv, kSb, a.flush);
  auto kern = KGemv<kW, kSa, kSb, kBl, kWd, kNv, kU>;
  AllowSmem(reinterpret_cast<const void*>(kern), pl.smem);
  const size_t outs = size_t(a.M) * a.N;
  if (size_t(pl.nsplit) * outs * 16 > kMaxWorkspace) pl.nsplit = 1;
  a.ws = pl.nsplit > 1 ? Workspace(size_t(pl.nsplit) * outs * 16, st) : nullptr;
  const dim3 grid(unsigned((A.rows + 127) / 128), unsigned(pl.nsplit));
  kern<<<grid, 128, pl.smem, st>>>(a, pl);
  MF_CUDA_CHECK(cudaGetLastError());
  if (pl.nsplit > 1) {
    KReduce<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a, pl.nsplit);
    MF_CUDA_CHECK(cudaGetLastError());
  }
}
template <int kW, int kSa, bool kBl, bool kWd, int kNv>
inline void RunGemvSb(const KArgs& a, const DeviceTensor& A,
                      const DeviceTensor& B, cudaStream_t st) {
  constexpr int kU = kW == 4 ? 4 : 2;
  if (SlicesOf(B.format) == 1)
    RunGemv<kW, kSa, 1, kBl, kWd, kNv, kU>(a, A, st);
  else
    RunGemv<kW, kSa, 2, kBl, kWd, kNv, kU>(a, A, st);
}
template <bool kBl, bool kWd, int kNv>
inline void RunGemvFmt(const KArgs& a, const DeviceTensor& A,
                       const DeviceTensor& B, cudaStream_t st) {
  switch (A.width) {
    case 4:
      RunGemvSb<4, 1, kBl, kWd, kNv>(a, A, B, st);
      break;
    case 6:
      if (SlicesOf(A.format) == 1)
        RunGemvSb<6, 1, kBl, kWd, kNv>(a, A, B, st);
      else
        RunGemvSb<6, 2, kBl, kWd, kNv>(a, A, B, st);
      break;
    default:
      RunGemvSb<8, 2, kBl, kWd, kNv>(a, A, B, st);
  }
}
template <int kNv>
inline void RunGemvBl(const KArgs& a, const DeviceTensor& A,
                      const DeviceTensor& B, cudaStream_t st) {
  if (!A.block)
    RunGemvFmt<false, false, kNv>(a, A, B, st);
  else if (WideD(A, B))
    RunGemvFmt<true, true, kNv>(a, A, B, st);
  else
    RunGemvFmt<true, false, kNv>(a, A, B, st);
}
inline void LaunchEmpty(const KArgs& a, cudaStream_t st) {
  const size_t outs = size_t(a.M) * a.N;
  if (!outs) return;
  KEmpty<<<unsigned((outs + 255) / 256), 256, 0, st>>>(a);
  MF_CUDA_CHECK(cudaGetLastError());
}
// Up to 8 vectors on the narrow GEMV kernel; returns false when it does not
// apply.
inline bool LaunchGemvNv(const KArgs& a, const DeviceTensor& A,
                         const DeviceTensor& B, cudaStream_t st) {
  const int nv = B.rows == 1 ? 1 : B.rows <= 4 ? 4 : 8;
  if (!GemvOk(A, B, nv)) return false;
  if (nv == 1)
    RunGemvBl<1>(a, A, B, st);
  else if (nv == 4)
    RunGemvBl<4>(a, A, B, st);
  else
    RunGemvBl<8>(a, A, B, st);
  return true;
}
}  // namespace detail

// Packs the M x N uint16 codes into the aligned Tensor layout: one thread per 8
// elements of a row.
__global__ void KPackRows(const uint16_t* codes, size_t M, size_t N, unsigned w,
                          uint8_t* out, size_t row_bytes) {
  const size_t gpr = (N + 7) / 8,
               t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= M * gpr) return;
  const size_t r = t / gpr, g = t % gpr;
  uint8_t* dst = out + r * row_bytes + g * w;
  const uint16_t* src = codes + r * N + g * 8;
  if (w == 16) {
    for (size_t i = 0; i < 8; ++i) {
      const uint16_t c = g * 8 + i < N ? src[i] : 0;
      dst[2 * i] = uint8_t(c);
      dst[2 * i + 1] = uint8_t(c >> 8);
    }
    return;
  }
  uint64_t buf = 0;
  for (unsigned i = 0; i < 8; ++i)
    buf |= uint64_t(g * 8 + i < N ? src[i] : 0) << (i * w);
  for (unsigned b = 0; b < w; ++b) dst[b] = uint8_t(buf >> (8 * b));
}

namespace detail {
// Runs launch(OutSpec) into a temporary code buffer and returns the packed host
// Tensor with flags.
template <class Launch>
inline Tensor RunToTensor(size_t M, size_t N, Format dst, int scale,
                          cudaStream_t st, Launch launch) {
  Tensor y(M, N, dst, scale);
  const size_t n = M * N;
  if (!n) return y;
  uint16_t* codes = nullptr;
  uint8_t* packed = nullptr;
  unsigned* fl = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&codes, n * 2));
  MF_CUDA_CHECK(cudaMalloc(&packed, y.StorageBytes() + 64));
  MF_CUDA_CHECK(cudaMemsetAsync(packed, 0, y.StorageBytes() + 64, st));
  MF_CUDA_CHECK(cudaMalloc(&fl, 4));
  MF_CUDA_CHECK(cudaMemsetAsync(fl, 0, 4, st));
  OutSpec o;
  o.kind = 0;
  o.dst = dst;
  o.scale = scale;
  o.ptr = codes;
  o.flags = fl;
  launch(o);
  const size_t threads = M * ((N + 7) / 8);
  KPackRows<<<unsigned((threads + 255) / 256), 256, 0, st>>>(
      codes, M, N, unsigned(y.Width()), packed, y.RowBytes());
  MF_CUDA_CHECK(cudaGetLastError());
  unsigned f = 0;
  MF_CUDA_CHECK(cudaMemcpyAsync(y.Data(), packed, y.StorageBytes(),
                                cudaMemcpyDeviceToHost, st));
  MF_CUDA_CHECK(cudaMemcpyAsync(&f, fl, 4, cudaMemcpyDeviceToHost, st));
  MF_CUDA_CHECK(cudaStreamSynchronize(st));
  cudaFree(codes);
  cudaFree(packed);
  cudaFree(fl);
  y.flags = f;
  return y;
}
template <class Launch>
inline std::vector<uint32_t> RunToFloat(size_t n, Source s, cudaStream_t st,
                                        Launch launch, unsigned* flags) {
  std::vector<uint32_t> r(n);
  if (!n) return r;
  const size_t eb = s == Source::kFP32 ? 4 : 2;
  void* d = nullptr;
  unsigned* fl = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&d, n * eb));
  MF_CUDA_CHECK(cudaMalloc(&fl, 4));
  MF_CUDA_CHECK(cudaMemsetAsync(fl, 0, 4, st));
  OutSpec o;
  o.kind = s == Source::kFP32 ? 1 : s == Source::kFP16 ? 2 : 3;
  o.ptr = d;
  o.flags = fl;
  launch(o);
  std::vector<uint8_t> h(n * eb);
  unsigned f = 0;
  MF_CUDA_CHECK(
      cudaMemcpyAsync(h.data(), d, n * eb, cudaMemcpyDeviceToHost, st));
  MF_CUDA_CHECK(cudaMemcpyAsync(&f, fl, 4, cudaMemcpyDeviceToHost, st));
  MF_CUDA_CHECK(cudaStreamSynchronize(st));
  for (size_t i = 0; i < n; ++i) {
    if (eb == 4)
      std::memcpy(&r[i], h.data() + 4 * i, 4);
    else {
      uint16_t v;
      std::memcpy(&v, h.data() + 2 * i, 2);
      r[i] = v;
    }
  }
  cudaFree(d);
  cudaFree(fl);
  if (flags) *flags = f;
  return r;
}
}  // namespace detail

// ---------------------------------------------------------------- public GEMV
// interface x is a 1 x K tensor (N = 1) or N x K for a small batch (up to 8
// uses the GEMV kernel). Returns false when the GEMV kernel does not apply;
// GemmOut (gemm.cuh) then picks another kernel.
inline bool GemvTry(const DeviceTensor& A, const DeviceTensor& X,
                    const OutSpec& out, cudaStream_t st = nullptr) {
  const KArgs a = detail::MakeArgs(A, X, out);
  if (A.rows == 0 || X.rows == 0) return true;
  return detail::LaunchGemvNv(a, A, X, st);
}
#endif  // __CUDACC__
}  // namespace mf::core::cuda
#endif  // MF_CORE_GEMV_CUH_
