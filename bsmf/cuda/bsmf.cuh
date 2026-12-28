// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// BSMF | CUDA host API: GEMV / GEMM of block-scaled MF weights (width 4 and 6) with MF8-A activations (a scale byte mu 2^x per block of 32; static MF8 is the case of equal
// bytes), exact accumulation, one rounding to MF16 codes (Pascal and newer, dp4a).
// The weights stay in the byte layout of the paper on the device. The activations (see bsmf.hpp, ActView) are decoded once on the
// host into two int8 planes with K = x0 + 2 x1 (x0 = K up to 127, x1 = K / 2 above: the lattice integers go up to 182), so every block sum is two dp4a chains.
// The results are bit-identical to bsmf::gemm_ref: the MF16 codes always (with Device::mf16a the MF16-A output: codes Y[n][m] and a scale byte per block of 32 outputs, see mf16.hpp),
// the exact 128-bit integers acc Q on request. The kernels are in bsmf_kernels.cuh and are
// instantiated by bsmf_inst.cu, one translation unit per (width, block size, N); link the objects built by the Makefile.
// Toolchain: nvcc with 128-bit integers in device code (CUDA 11.5 or newer) and a host compiler with __int128 (GCC, Clang); sm_61 or newer.
// Launch errors are reported as exceptions (cudaGetLastError after every launch).
#ifndef BSMF_CUH
#define BSMF_CUH
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "../cpu/bsmf.hpp"

namespace bsmf { namespace cuda {

#define BSMF_CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_)); } while (0)

struct Args {
    const uint8_t* elem; const uint8_t* rel; const uint8_t* rowcode;   // weights
    size_t el_stride, rel_stride;
    const int8_t* xk0; const int8_t* xk1;                               // activations: two int8 planes, N x K each
    const uint8_t* xs; size_t xs_stride;                                // scale byte of every block of 32 activations, N x ceil(K / 32), row stride
    size_t K, M;
    int64_t* out_hi; uint64_t* out_lo; uint16_t* out_code;              // M x N: exact acc Q (hi, lo; null: not written) and MF16 codes
    uint8_t* out_scale; size_t ys, ss;                                  // MF16-A (out_scale not null): codes Y[n][m] with row stride ys, scale bytes of the blocks of 32 outputs with row stride ss
    int64_t mt; int E;                                                  // significand and exponent of the output scaling (mf16_scales)
    const int32_t* tabT; const int64_t* tabQ;                           // relative-code table T and row-scale lattice Q (device copies)
};

// Device copy of a BSMF weight tensor and of decoded activations.
struct Device {
    uint8_t *elem = nullptr, *rel = nullptr, *rowcode = nullptr;
    int8_t *xk0 = nullptr, *xk1 = nullptr; uint8_t* xs = nullptr; size_t xs_stride = 0;
    int64_t* hi = nullptr; uint64_t* lo = nullptr; uint16_t* code = nullptr; uint8_t* scale = nullptr;
    int32_t* tabT = nullptr; int64_t* tabQ = nullptr;
    size_t M = 0, N = 0, K = 0, el_stride = 0, rel_stride = 0; int w = 0, b = 0;
    int64_t mt = 0; int E = 0; bool exact = false;                       // exact: also write the 128-bit results (tests; set before upload)
    bool mf16a = false; size_t ys = 0, ss = 0;                           // MF16-A output (set before the call, read by make_args): codes Y[n][m], row stride ys uint16; scale bytes, row stride ss
    Device() = default;
    Device(const Device&) = delete;                                      // the buffers have one owner
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(elem); cudaFree(rel); cudaFree(rowcode); cudaFree(xk0); cudaFree(xk1); cudaFree(xs); cudaFree(hi); cudaFree(lo); cudaFree(code); cudaFree(scale); cudaFree(tabT); cudaFree(tabQ); }
};

// The two int8 planes of an MF8 lattice integer: x0 + 2 x1 = k, |x0|, |x1| <= 127.
inline void split_k(int k, int8_t& x0, int8_t& x1) { if (k > 127 || k < -127) { x0 = 0; x1 = int8_t(k / 2); } else { x0 = int8_t(k); x1 = 0; } }

// Uploads the weights (bytes of the layout, parsed) and the activations (decoded to int8 planes on the host); ko: exponent of the static output scale.
inline void upload(Device& d, const View& A, const ActView& X, int ko = 0) {
    if ((A.w != 4 && A.w != 6) || (A.b != 8 && A.b != 16 && A.b != 32) || A.cols % 32 || X.rows < 1 || A.cols != X.cols) throw std::invalid_argument("unsupported shape");
    d.xs_stride = align16(A.cols / 32);
    d.M = A.rows; d.N = X.rows; d.K = A.cols; d.w = A.w; d.b = A.b; d.el_stride = A.el_stride; d.rel_stride = A.rel_stride;
    BSMF_CUDA_CHECK(cudaMalloc(&d.elem, A.el_stride * A.rows)); BSMF_CUDA_CHECK(cudaMemcpy(d.elem, A.elem, A.el_stride * A.rows, cudaMemcpyHostToDevice));
    BSMF_CUDA_CHECK(cudaMalloc(&d.rel, A.rel_stride * A.rows)); BSMF_CUDA_CHECK(cudaMemcpy(d.rel, A.relcode, A.rel_stride * A.rows, cudaMemcpyHostToDevice));
    BSMF_CUDA_CHECK(cudaMalloc(&d.rowcode, A.rows)); BSMF_CUDA_CHECK(cudaMemcpy(d.rowcode, A.rowcode, A.rows, cudaMemcpyHostToDevice));
    const Lut lut = make_lut(8);
    std::vector<int8_t> x0(X.rows * X.cols), x1(X.rows * X.cols);
    for (size_t n = 0; n < X.rows; ++n) for (size_t k = 0; k < X.cols; ++k) split_k(lut.v[X.codes[n * X.stride + k]], x0[n * X.cols + k], x1[n * X.cols + k]);
    BSMF_CUDA_CHECK(cudaMalloc(&d.xk0, x0.size())); BSMF_CUDA_CHECK(cudaMemcpy(d.xk0, x0.data(), x0.size(), cudaMemcpyHostToDevice));
    BSMF_CUDA_CHECK(cudaMalloc(&d.xk1, x1.size())); BSMF_CUDA_CHECK(cudaMemcpy(d.xk1, x1.data(), x1.size(), cudaMemcpyHostToDevice));
    // scale bytes: those of MF8-A; static MF8 is byte 0 (mu 8, x 0) with the exponent kx - 3
    std::vector<uint8_t> xs(d.xs_stride * X.rows, 0);
    if (X.scale) for (size_t n = 0; n < X.rows; ++n) std::memcpy(xs.data() + n * d.xs_stride, X.scale + n * X.sstride, A.cols / 32);
    BSMF_CUDA_CHECK(cudaMalloc(&d.xs, xs.size())); BSMF_CUDA_CHECK(cudaMemcpy(d.xs, xs.data(), xs.size(), cudaMemcpyHostToDevice));
    if (d.exact) { BSMF_CUDA_CHECK(cudaMalloc(&d.hi, A.rows * X.rows * 8)); BSMF_CUDA_CHECK(cudaMalloc(&d.lo, A.rows * X.rows * 8)); }
    d.ys = mf16a_ystride(A.rows); d.ss = mf16a_sstride(A.rows);
    BSMF_CUDA_CHECK(cudaMalloc(&d.code, d.ys * X.rows * 2)); BSMF_CUDA_CHECK(cudaMalloc(&d.scale, d.ss * X.rows));     // M x N codes (static) or N rows of ys codes (MF16-A)
    int64_t q[256]; for (int i = 0; i < 256; ++i) q[i] = kQ.q[i];
    BSMF_CUDA_CHECK(cudaMalloc(&d.tabT, sizeof(A.T))); BSMF_CUDA_CHECK(cudaMemcpy(d.tabT, A.T, sizeof(A.T), cudaMemcpyHostToDevice));
    BSMF_CUDA_CHECK(cudaMalloc(&d.tabQ, sizeof(q))); BSMF_CUDA_CHECK(cudaMemcpy(d.tabQ, q, sizeof(q), cudaMemcpyHostToDevice));
    mf16_scales(A.t, X.scale ? X.kx : X.kx - 3, ko, d.mt, d.E);
}

// The kernels live in bsmf_kernels.cuh and are instantiated one per translation unit (bsmf_inst.cu, see the Makefile).
template <int W, int B, int N> void run_gemv(const Args& a, int R, cudaStream_t st);
template <int W, int B> void run_gemm(const Args& a, size_t N, cudaStream_t st);
#ifndef BSMF_KERNELS_ONLY
inline Args make_args(const Device& d) {
    return Args{d.elem, d.rel, d.rowcode, d.el_stride, d.rel_stride, d.xk0, d.xk1, d.xs, d.xs_stride, d.K, d.M, d.exact ? d.hi : nullptr, d.exact ? d.lo : nullptr, d.code, d.mf16a ? d.scale : nullptr, d.ys, d.ss, d.mt, d.E, d.tabT, d.tabQ};
}
// Rows per warp: the activation loads are shared by the rows of a warp.
inline int rows_per_warp(int W, int B, int N) {
    if (N == 1) return 2;
    if (N == 2) return (W == 4 && B == 8) ? 4 : 2;
    if (N == 3) return B == 32 ? 2 : 4;
    if (N == 4) return (W == 4 && B == 16) ? 4 : 2;
    return (W == 6 && B == 16 && N == 8) ? 1 : 2;
}
template <int W, int B> inline void dispatch_gemv(const Device& d, cudaStream_t st, int R) {
    const Args a = make_args(d);
    if (!R) R = rows_per_warp(W, B, int(d.N));
    switch (d.N) {
    case 1: run_gemv<W, B, 1>(a, R, st); break; case 2: run_gemv<W, B, 2>(a, R, st); break; case 3: run_gemv<W, B, 3>(a, R, st); break;
    case 4: run_gemv<W, B, 4>(a, R, st); break; case 5: run_gemv<W, B, 5>(a, R, st); break; case 6: run_gemv<W, B, 6>(a, R, st); break;
    case 7: run_gemv<W, B, 7>(a, R, st); break; default: run_gemv<W, B, 8>(a, R, st);
    }
}
// out = A * X^T: MF16 codes (M x N; with d.mf16a: MF16-A, codes Y[n][m] and scale bytes) and, with d.exact, the exact 128-bit integers. N <= 8: GEMV kernels, otherwise the tiled GEMM kernels (force = 1).
inline void gemv(const Device& d, cudaStream_t st = 0, int R = 0, int force = 0) {
    if (d.N > 8 || force == 1) {
        const Args a = make_args(d);
        if (d.w == 4) { if (d.b == 8) run_gemm<4, 8>(a, d.N, st); else if (d.b == 16) run_gemm<4, 16>(a, d.N, st); else run_gemm<4, 32>(a, d.N, st); }
        else { if (d.b == 8) run_gemm<6, 8>(a, d.N, st); else if (d.b == 16) run_gemm<6, 16>(a, d.N, st); else run_gemm<6, 32>(a, d.N, st); }
        return;
    }
    if (d.w == 4) { if (d.b == 8) dispatch_gemv<4, 8>(d, st, R); else if (d.b == 16) dispatch_gemv<4, 16>(d, st, R); else dispatch_gemv<4, 32>(d, st, R); }
    else { if (d.b == 8) dispatch_gemv<6, 8>(d, st, R); else if (d.b == 16) dispatch_gemv<6, 16>(d, st, R); else dispatch_gemv<6, 32>(d, st, R); }
}
#endif // BSMF_KERNELS_ONLY
inline void download(const Device& d, std::vector<i128>& out) {           // exact results; needs d.exact
    std::vector<int64_t> hi(d.M * d.N); std::vector<uint64_t> lo(d.M * d.N);
    BSMF_CUDA_CHECK(cudaMemcpy(hi.data(), d.hi, hi.size() * 8, cudaMemcpyDeviceToHost)); BSMF_CUDA_CHECK(cudaMemcpy(lo.data(), d.lo, lo.size() * 8, cudaMemcpyDeviceToHost));
    out.resize(hi.size()); for (size_t i = 0; i < hi.size(); ++i) out[i] = join128(hi[i], lo[i]);
}
inline void download_codes(const Device& d, std::vector<uint16_t>& out) {
    out.resize(d.M * d.N); BSMF_CUDA_CHECK(cudaMemcpy(out.data(), d.code, out.size() * 2, cudaMemcpyDeviceToHost));
}
inline void download_codes_a(const Device& d, std::vector<uint16_t>& codes, std::vector<uint8_t>& scales) {   // MF16-A: N rows of ys codes and N rows of ss scale bytes
    codes.resize(d.N * d.ys); scales.resize(d.N * d.ss);
    BSMF_CUDA_CHECK(cudaMemcpy(codes.data(), d.code, codes.size() * 2, cudaMemcpyDeviceToHost)); BSMF_CUDA_CHECK(cudaMemcpy(scales.data(), d.scale, scales.size(), cudaMemcpyDeviceToHost));
}
}} // namespace bsmf::cuda
#endif // BSMF_CUH
