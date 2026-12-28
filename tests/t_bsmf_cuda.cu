// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// BSMF CUDA kernels against the scalar CPU reference: bit-identical exact results (128 bit) and MF16 codes, for static MF8 and MF8-A activations, and the MF16-A output (codes and
// scale bytes of the blocks of 32 outputs, padding included); the device versions of the MF16-A scale rule and of the division rounding against the host ones.
// Run on one device: CUDA_VISIBLE_DEVICES=<id> ./tests/t_bsmf_cuda
// Mutation experiments (every run must fail): make mutate-bsmf MUT=A_GT|A_MU|D16, see the Makefile.
#include <cstdio>
#include <map>
#include <string>
#include <type_traits>
#include "../bsmf/cuda/bsmf.cuh"
#include "bsmf_common.hpp"
static_assert(!std::is_copy_constructible<bsmf::cuda::Device>::value && !std::is_copy_assignable<bsmf::cuda::Device>::value, "a Device owns its device buffers");
static size_t cases = 0, fails = 0; static std::map<std::string, size_t> failed_by;
static void check_a_out(const char* tag, int w, int b, size_t M, size_t N, size_t K, int mode, bool mfa, const bsmf::View& A, const bsmf::ActView& X, int ko, const std::vector<bsmf::i128>& want) {
    // MF16-A output: the scalar reference with the scale bytes; the CUDA codes and bytes must be equal in every position (padding included), the canary fills the buffers first
    {
        const size_t ys = bsmf::mf16a_ystride(M), ss = bsmf::mf16a_sstride(M);
        std::vector<bsmf::i128> wa(M * N, 5); std::vector<uint16_t> wca(N * ys, 0xABCD); std::vector<uint8_t> wsa(N * ss, 0xAB);
        { bsmf::Out o; o.exact = wa.data(); o.code = wca.data(); o.scale = wsa.data(); o.ystride = ys; o.sstride = ss; bsmf::mf16_scales(A.t, X.kx, ko, o.mt, o.E); bsmf::gemm_ref(A, X, o); }
        bsmf::cuda::Device da_; da_.exact = true; da_.mf16a = true; bsmf::cuda::upload(da_, A, X, ko);
        std::vector<bsmf::i128> wa8 = wa; if (!mfa) for (auto& v : wa8) v *= 8;
        // rows per warp R (0: default) and the tiled kernels for small N (force) of the GEMV path
        for (int rf = 0; rf < 5; ++rf) {
            const int R = rf == 0 || rf == 4 ? 0 : 1 << (rf - 1), force = rf == 4;
            if (rf >= 1 && (N > 8 || (rf == 3 && N > 4))) continue;
            BSMF_CUDA_CHECK(cudaMemset(da_.code, 0xAB, da_.ys * N * 2)); BSMF_CUDA_CHECK(cudaMemset(da_.scale, 0xAB, da_.ss * N));
            bsmf::cuda::gemv(da_, 0, R, force); BSMF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<bsmf::i128> ga; std::vector<uint16_t> gca; std::vector<uint8_t> gsa; bsmf::cuda::download(da_, ga); bsmf::cuda::download_codes_a(da_, gca, gsa);
            ++cases;
            if (ga != wa8 || gca != wca || gsa != wsa) { ++fails; ++failed_by[std::string(tag) + (mfa ? " MF16-A A w" : " MF16-A static w") + std::to_string(w)]; if (fails < 10) printf("FAIL MF16-A %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d mfa=%d R=%d force=%d (exact %s, codes %s, scales %s)\n", tag, w, b, M, N, K, mode, int(mfa), R, force, ga == wa8 ? "ok" : "differ", gca == wca ? "ok" : "differ", gsa == wsa ? "ok" : "differ"); }
        }
        // static identity: an output scale with every |N_j| 2^E below 2^14 puts all blocks in the static range: scale bytes 0 and the codes of the static kernel
        bsmf::u128 mx = 0; for (const auto v : want) { const bsmf::u128 m = v < 0 ? bsmf::u128(0) - bsmf::u128(v) : bsmf::u128(v); mx = std::max(mx, m); }
        int64_t mt0; int E0; bsmf::mf16_scales(A.t, X.kx, 0, mt0, E0); const bsmf::u128 mxm = mx * bsmf::u128(mt0 < 0 ? -mt0 : mt0); const int ko2 = E0 - (14 - bsmf::bit_length(mxm));
        bsmf::cuda::Device d1, d2; d1.mf16a = false; d2.mf16a = true; bsmf::cuda::upload(d1, A, X, ko2); bsmf::cuda::upload(d2, A, X, ko2);
        bsmf::cuda::gemv(d1); bsmf::cuda::gemv(d2); BSMF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> c1, c2; std::vector<uint8_t> s2; bsmf::cuda::download_codes(d1, c1); bsmf::cuda::download_codes_a(d2, c2, s2);
        bool ok = true; for (size_t n = 0; n < N; ++n) { for (size_t m = 0; m < M; ++m) ok &= c2[n * d2.ys + m] == c1[m * N + n]; for (size_t k = 0; k < (M + 31) / 32; ++k) ok &= s2[n * d2.ss + k] == 0; }
        ++cases; if (!ok) { ++fails; ++failed_by[std::string(tag) + " MF16-A identity w" + std::to_string(w)]; if (fails < 10) printf("FAIL MF16-A static identity %s w=%d b=%d M=%zu N=%zu K=%zu\n", tag, w, b, M, N, K); }
    }
}
static void run_one(std::mt19937& g, const char* tag, int w, int b, size_t M, size_t N, size_t K, int mode, bool mfa) {
    auto da = random_tensor(g, M, K, w, b, mode > 0), dx = random_act(g, N, K, int(g() % 5) - 2, mode > 0, mfa);
    if (mode >= 2) { saturate(da, mode == 3, g); saturate_act(dx, mode == 3, g); }                   // every element at the top node (mode 3: random signs), MF8-A: largest scale byte
    const bsmf::View A = bsmf::parse(da.data(), da.size()); const bsmf::ActView X = bsmf::parse_act(dx.data(), dx.size());
    const int ko = int(g() % 7) - 3;
    std::vector<bsmf::i128> want(M * N), got; std::vector<uint16_t> wc(M * N), gc;
    { bsmf::Out o; o.exact = want.data(); o.code = wc.data(); bsmf::mf16_scales(A.t, X.kx, ko, o.mt, o.E); bsmf::gemm_ref(A, X, o); }
    bsmf::cuda::Device d; d.exact = true; bsmf::cuda::upload(d, A, X, ko); bsmf::cuda::gemv(d); BSMF_CUDA_CHECK(cudaDeviceSynchronize());
    bsmf::cuda::download(d, got); bsmf::cuda::download_codes(d, gc);
    ++cases;
    check_a_out(tag, w, b, M, N, K, mode, mfa, A, X, ko, want);
    // static MF8 runs as MF8-A with scale byte 0 (mu 8) and the exponent kx - 3: the exact results are 8 times those of the static reference, the codes equal
    if (!mfa) for (auto& v : want) v *= 8;
    if (got != want || gc != wc) { ++fails; ++failed_by[std::string(tag) + (mfa ? " A w" : " static w") + std::to_string(w)]; if (fails < 10) printf("FAIL %s w=%d b=%d M=%zu N=%zu K=%zu mode=%d mfa=%d (exact %s, codes %s)\n", tag, w, b, M, N, K, mode, int(mfa), got == want ? "ok" : "differ", gc == wc ? "ok" : "differ"); }
}
static void run_case(std::mt19937& g, const char* tag, int w, int b, size_t M, size_t N, size_t K, int mode) { for (int mfa = 0; mfa < 2; ++mfa) run_one(g, tag, w, b, M, N, K, mode, mfa); }
// Scale rule at its boundary inside the kernels (make_boundary in bsmf_common.hpp), one output scale ko after the other.
static void boundary_case(std::mt19937& g, int w, int b, size_t M, size_t N, size_t K) {
    std::vector<uint8_t> da, dx; make_boundary(g, w, b, M, N, K, da, dx);
    const bsmf::View A = bsmf::parse(da.data(), da.size()); const bsmf::ActView X = bsmf::parse_act(dx.data(), dx.size());
    for (int ko = -9; ko <= 9; ++ko) {
        std::vector<bsmf::i128> want(M * N); { bsmf::Out o; o.exact = want.data(); bsmf::gemm_ref(A, X, o); }
        check_a_out("boundary", w, b, M, N, K, 0, true, A, X, ko, want);
    }
}
// Device versions of mf16a_need and round_mf16_div against the host ones on random values and on the boundaries of the scale rule and ties of the rounding.
struct VecA { int64_t hi; uint64_t lo; int e; uint32_t mu; };
__global__ void a_unit_kernel(const VecA* v, size_t n, uint32_t* need, uint16_t* code) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    const bsmf::i128 num = (bsmf::i128(v[i].hi) << 64) | bsmf::i128(v[i].lo);
    need[i] = bsmf::mf16a_need((bsmf::u128(uint64_t(v[i].hi)) << 64) | bsmf::u128(v[i].lo), v[i].e);
    code[i] = bsmf::round_mf16_div(num, v[i].e, v[i].mu);
}
static void unit_a(std::mt19937_64& g) {
    std::vector<VecA> v;
    auto rnd = [&](int bits) { bsmf::u128 x = (bsmf::u128(g()) << 64) | g(); return bits >= 128 ? x : x & ((bsmf::u128(1) << bits) - 1); };
    for (int i = 0; i < 1500000; ++i) {
        const int bits = 1 + int(g() % 106); bsmf::u128 P = rnd(bits); if (g() & 1) P = bsmf::u128(0) - P;                 // the raw two's-complement bits go to both functions: half of the values are huge and exercise saturation (byte 127); the boundary loops below cover the real range
        v.push_back(VecA{int64_t(P >> 64), uint64_t(P), int(g() % 190) - 150, 8 + uint32_t(g() % 8)});
    }
    for (int e3 = -140; e3 <= 40; ++e3) for (int x = 0; x < 16; ++x) for (int i = 0; i < 8; ++i) {                          // the boundaries P 2^e3 = (8 + i) Kmax 2^x
        const bsmf::u128 T = bsmf::u128(bsmf::kMf16Kmax) * (8 + i) << x; if (e3 > 0 && (T & ((bsmf::u128(1) << e3) - 1))) continue;
        const bsmf::u128 P = e3 <= 0 ? T << -e3 : T >> e3; if (bsmf::bit_length(P) > 106) continue;
        for (int d = -2; d <= 2; ++d) { const bsmf::u128 Q = P + bsmf::u128(int64_t(d)); v.push_back(VecA{int64_t(Q >> 64), uint64_t(Q), e3, 8 + uint32_t(i)}); }
    }
    for (uint32_t mu = 8; mu < 16; ++mu) for (int s = 1; s < 70; ++s) for (uint32_t m : {0u, 1u, 100u, bsmf::kMf16Knee - 1, bsmf::kMf16Knee, bsmf::kMf16Knee + 1, bsmf::kMf16Knee + 2, bsmf::kMf16Top - 1, bsmf::kMf16Top, bsmf::kMf16Top + 1}) for (int d = -1; d <= 1; ++d) {   // ties of the division rounding
        const uint32_t ka = m + (m > bsmf::kMf16Knee ? m - bsmf::kMf16Knee : 0), kb = m + 1 + (m + 1 > bsmf::kMf16Knee ? m + 1 - bsmf::kMf16Knee : 0);
        const bsmf::i128 Q = (bsmf::i128(ka + kb) * mu << (s - 1)) + d; if (bsmf::bit_length(bsmf::u128(Q)) > 106) continue;
        v.push_back(VecA{int64_t(Q >> 64), uint64_t(Q), -s, mu}); v.push_back(VecA{int64_t((-Q) >> 64), uint64_t(-Q), -s, mu});
    }
    VecA* dv; uint32_t* dn; uint16_t* dc; BSMF_CUDA_CHECK(cudaMalloc(&dv, v.size() * sizeof(VecA))); BSMF_CUDA_CHECK(cudaMalloc(&dn, v.size() * 4)); BSMF_CUDA_CHECK(cudaMalloc(&dc, v.size() * 2));
    BSMF_CUDA_CHECK(cudaMemcpy(dv, v.data(), v.size() * sizeof(VecA), cudaMemcpyHostToDevice));
    a_unit_kernel<<<unsigned((v.size() + 255) / 256), 256>>>(dv, v.size(), dn, dc); BSMF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> hn(v.size()); std::vector<uint16_t> hc(v.size()); BSMF_CUDA_CHECK(cudaMemcpy(hn.data(), dn, v.size() * 4, cudaMemcpyDeviceToHost)); BSMF_CUDA_CHECK(cudaMemcpy(hc.data(), dc, v.size() * 2, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        const bsmf::i128 num = (bsmf::i128(v[i].hi) << 64) | bsmf::i128(v[i].lo);
        const uint32_t wn = bsmf::mf16a_need((bsmf::u128(uint64_t(v[i].hi)) << 64) | bsmf::u128(v[i].lo), v[i].e); const uint16_t wc = bsmf::round_mf16_div(num, v[i].e, v[i].mu);
        if (hn[i] != wn || hc[i] != wc) { if (++bad < 5) printf("FAIL device MF16-A helpers: value %zu (need %u/%u, code %u/%u)\n", i, hn[i], wn, hc[i], wc); }
    }
    ++cases; if (bad) { ++fails; ++failed_by["device helpers"]; }
    printf("device MF16-A helpers: %zu values, %s\n", v.size(), bad ? "FAILED" : "OK");
    cudaFree(dv); cudaFree(dn); cudaFree(dc);
}
int main() {
    std::mt19937 g(7); { std::mt19937_64 g64(11); unit_a(g64); }
    int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); printf("device: %s\n", p.name);
    // the two int8 planes of every MF8 code: x0 + 2 x1 = K, both within int8
    { const bsmf::Lut lut = bsmf::make_lut(8); bool ok = true;
      for (int c = 0; c < 256; ++c) { int8_t x0, x1; bsmf::cuda::split_k(lut.v[c], x0, x1); ok &= (x0 + 2 * x1 == lut.v[c]) && x0 >= -127 && x1 >= -127; }
      if (!ok) { ++fails; printf("FAIL plane split\n"); } else printf("plane split: all 256 codes OK\n"); }
    for (int w : {4, 6}) for (int b : {8, 16, 32}) for (size_t M : {size_t(1), size_t(7), size_t(31), size_t(32), size_t(33), size_t(64), size_t(97), size_t(1000)}) for (size_t K : {size_t(32), size_t(96), size_t(256), size_t(1024), size_t(4096)})
    for (size_t N : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(8), size_t(9), size_t(33), size_t(70)}) for (int mode = 0; mode < 2; ++mode) {
        if (K % size_t(b)) continue;
        run_case(g, "gemv/gemm", w, b, M, N, K, mode);
    }
    // N of at least 64 (the 128 x 64 kernel), random, extreme and saturated operands: every element at the top node, every relative code 0, top row scales
    for (int w : {4, 6}) for (int b : {8, 16, 32}) for (size_t M : {size_t(5), size_t(33), size_t(130), size_t(257)}) for (size_t K : {size_t(32), size_t(96), size_t(544), size_t(4096), size_t(8192)}) for (size_t N : {size_t(64), size_t(65), size_t(128), size_t(131), size_t(300)}) for (int mode = 0; mode < 4; ++mode) {
        if (K % size_t(b) || (K > 4096 && M > 5)) continue;
        run_case(g, "wide", w, b, M, N, K, mode);
    }
    // the scale rule at exact boundaries inside the kernels (all kernel families: N < 64, N >= 64, GEMV)
    for (int w : {4, 6}) for (int b : {8, 16, 32}) for (size_t M : {size_t(5), size_t(32), size_t(70), size_t(130), size_t(257)}) for (size_t N : {size_t(1), size_t(3), size_t(8), size_t(9), size_t(70)}) for (int rep = 0; rep < 2; ++rep) boundary_case(g, w, b, M, N, 96);
    // long rows (K up to 32768), saturated operands included
    for (int w : {4, 6}) for (int b : {8, 16, 32}) for (size_t M : {size_t(5), size_t(64)}) for (size_t K : {size_t(16384), size_t(32768)}) for (size_t N : {size_t(1), size_t(3), size_t(8), size_t(40)}) for (int mode = 0; mode < 4; ++mode) {
        run_case(g, "long", w, b, M, N, K, mode);
    }
    // the largest rows of the 128 x 64 kernel and of the others, saturated
    for (int w : {4, 6}) for (int b : {16, 32}) for (size_t N : {size_t(1), size_t(8), size_t(130)}) for (int mode = 2; mode < 4; ++mode) run_case(g, "max", w, b, 6, N, 65536, mode);
    // very long rows, saturated: the int64 sums (there is no widening interval; the int32 sums stay inside one block of 32)
    for (int w : {4, 6}) for (int b : {8, 32}) for (size_t N : {size_t(1), size_t(3), size_t(8), size_t(40)}) for (int mode = 2; mode < 4; ++mode) run_case(g, "xlong", w, b, 3, N, 196608, mode);
    for (auto& kv : failed_by) printf("  failures in %s: %zu\n", kv.first.c_str(), kv.second);
    printf("bsmf cuda: %zu cases, %s (%zu failures)\n", cases, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
