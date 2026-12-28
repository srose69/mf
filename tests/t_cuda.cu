// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// GPU vs reference: bit-exact comparison with mf::ref::gemm / gemm_float. Any argument: quick run (one format pair).
#include <cstdio>
#include <random>
#include <vector>
#include "../quant.hpp"
#include "../gemm.cuh"
using namespace mf;
using mf::cuda::DeviceTensor;
static int fails = 0, cases = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 40) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static const Format QU_FORMATS[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U};
static std::mt19937 g(2026);

// Random tensor; mode 0: random codes, 1: extreme codes (max magnitude), 2: zeros with random signs, 3: sparse
static Tensor make(size_t r, size_t c, Format f, int scale, int block, int mode) {
    Tensor t(r, c, f, scale, block);
    const uint32_t lim = 1u << bits_of(f), sign = lim >> 1;
    for (size_t i = 0; i < t.size(); ++i) {
        uint32_t code;
        switch (mode) {
        case 1: code = (sign - 1) | ((g() & 1) ? sign : 0); break;
        case 2: code = (g() & 1) ? sign : 0; break;
        case 3: code = (g() % 8 == 0) ? g() % lim : ((g() & 1) ? sign : 0); break;
        default: code = g() % lim;
        }
        t.set(i, code);
    }
    if (block) for (size_t i = 0; i < r * t.blocks_per_row(); ++i) {
        uint32_t code = mode == 1 ? 0x7FFF : mode == 2 ? (g() & 1) * 0x8000u : g() % 65536;
        if (mode == 0 && (g() & 3)) code &= 0x7FFF;   // mostly positive scales, some negative
        t.set_bscale(i / t.blocks_per_row(), i % t.blocks_per_row(), uint16_t(code));
    }
    return t;
}
static bool same(const Tensor& a, const Tensor& b) {
    if (a.size() != b.size() || a.flags != b.flags) return false;
    for (size_t i = 0; i < a.size(); ++i) if (a.get(i) != b.get(i)) return false;
    // padding must stay zero in the packed output
    return std::memcmp(a.data(), b.data(), a.storage_bytes()) == 0;
}

static void run_case(Format fa, Format fb, size_t M, size_t N, size_t K, int block, int mode, Format dst, int osc, bool check_float) {
    int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
    Tensor A = make(M, K, fa, sa, block, mode), B = make(N, K, fb, sb, block, mode == 3 ? 0 : mode);
    DeviceTensor dA(A), dB(B);
    Options o; o.out = dst; o.scale = osc; o.beta = Scalar(0);
    Tensor want = ref::gemm(A, B, o, nullptr);
    Tensor got = N == 1 && (g() & 1) ? cuda::gemv(dA, dB, dst, osc) : cuda::gemm(dA, dB, dst, osc);
    ++cases;
    CHECK(same(got, want), "MF out %s x %s M=%zu N=%zu K=%zu block=%d mode=%d dst=%s flags %u/%u", name(fa), name(fb), M, N, K, block, mode, name(dst), got.flags, want.flags);
    if (check_float) for (Source s : {Source::FP32, Source::FP16, Source::BF16}) {
        std::vector<uint32_t> w(M * N);
        ref::gemm_float(A, B, s, w.data());
        auto r = cuda::gemm_float(dA, dB, s);
        bool ok = r.size() == w.size();
        size_t bad = 0;
        for (size_t i = 0; ok && i < w.size(); ++i) if (r[i] != (s == Source::FP32 ? w[i] : (w[i] & 0xffff))) { ok = false; bad = i; }
        CHECK(ok, "float out %d %s x %s M=%zu N=%zu K=%zu block=%d mode=%d first bad %zu", int(s), name(fa), name(fb), M, N, K, block, mode, bad);
        ++cases;
    }
}

int main(int argc, char** argv) {
    int dev = 0; MF_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp pr; MF_CUDA_CHECK(cudaGetDeviceProperties(&pr, dev));
    printf("device: %s\n", pr.name);
    const bool quick = argc > 1;
    // 1. all pairs of Q/U formats, unblocked and blocked, several shapes and data modes
    for (Format fa : QU_FORMATS) for (Format fb : QU_FORMATS) {
        const bool wide = bits_of(fa) == 16 || bits_of(fb) == 16;
        for (int block : {0, 32, 64}) for (int mode : {0, 1, 2, 3}) {
            for (auto shape : std::vector<std::array<size_t, 3>>{{37, 1, 96}, {33, 5, 160}, {70, 19, 128}, {17, 8, 32}, {41, 40, 96}}) {
                if (wide && shape[0] * shape[1] * shape[2] > 300000) continue;
                size_t K = shape[2];
                if (block && K % size_t(block)) K = (K / size_t(block) + 1) * size_t(block);
                Format dst = Format((g() % 8));
                run_case(fa, fb, shape[0], shape[1], K, block, mode, dst, int(g() % 9) - 4, mode != 1 || shape[1] == 1);
            }
        }
        if (quick) break;
    }
    printf("section 1 done: %d cases, %d failures\n", cases, fails);
    // 2. odd K (generic path), blocks that do not divide K, large blocks
    for (auto fa : {Format::MF4_Q, Format::MF6_Q, Format::MF8_Q, Format::MF16_Q}) for (auto fb : {Format::MF8_Q, Format::MF4_U}) {
        run_case(fa, fb, 9, 3, 37, 0, 0, Format::MF8_Q, 0, true);
        run_case(fa, fb, 9, 3, 100, 32, 0, Format::MF16_Q, 1, true);   // K % block != 0
        run_case(fa, fb, 5, 2, 512, 256, 0, Format::MF8_Q, 0, true);   // block 256
        run_case(fa, fb, 4, 2, 1024, 512, 1, Format::MF16_Q, 0, true);
        run_case(fa, fb, 9, 3, 288, 96, 0, Format::MF8_Q, 0, true);      // 3 groups per block (not a power of two)
        run_case(fa, fb, 9, 40, 288, 96, 0, Format::MF8_Q, 0, true);
        run_case(fa, fb, 20, 40, 1024, 256, 1, Format::MF16_Q, 2, true);  // d_b needs int64 (wide_d), tile kernel
        run_case(fa, fb, 70, 1, 1000, 64, 0, Format::MF8_Q, 0, true);    // K tail with blocks
        run_case(fa, fb, 70, 33, 1001, 128, 3, Format::MF8_Q, 0, true);
        run_case(fa, fb, 70, 33, 37, 0, 3, Format::MF8_Q, 0, true);
        run_case(fa, fb, 3, 2, 8192, 8192, 1, Format::MF16_Q, 0, true);   // one block of 8192, long
    }
    // 3. long K: int32 flush boundaries with extreme codes
    for (size_t K : {size_t(65536), size_t(262144), size_t(300000 / 32 * 32)}) for (int block : {0, 32, 128}) {
        run_case(Format::MF8_Q, Format::MF8_Q, 3, 1, K, block, 1, Format::MF16_Q, 6, true);
        run_case(Format::MF8_Q, Format::MF8_Q, 40, 2, K, block, 1, Format::MF16_Q, 6, false);
        run_case(Format::MF6_Q, Format::MF8_U, 70, 17, K / 8, block, 1, Format::MF16_Q, 6, false);
        run_case(Format::MF4_Q, Format::MF6_U, 3, 70, K / 8, block, 1, Format::MF16_Q, 3, false);
    }
    // 3b. skinny shapes: split-K over the K axis (grid must fill the SMs), all kernels
    for (int block : {0, 32, 256}) {
        run_case(Format::MF4_Q, Format::MF8_Q, 20, 1, 65536, block, 0, Format::MF16_Q, 3, true);     // GEMV split-K
        run_case(Format::MF8_Q, Format::MF8_Q, 3, 1, 100000, block, 1, Format::MF16_Q, 6, true);      // extremes, odd K
        run_case(Format::MF6_U, Format::MF4_Q, 5, 8, 32768, block, 0, Format::MF16_Q, 2, true);       // NV = 8 split-K
        run_case(Format::MF6_Q, Format::MF8_U, 70, 40, 16384, block, 0, Format::MF16_Q, 2, false);    // tile split-K
        run_case(Format::MF4_U, Format::MF4_Q, 16, 33, 40000, block, 3, Format::MF8_Q, 0, false);     // tile (4,1) split-K
        run_case(Format::MF16_Q, Format::MF8_Q, 7, 3, 20000, block, 0, Format::MF16_Q, 0, true);      // wide split-K
        run_case(Format::MF8_Q, Format::MF16_U, 40, 36, 5000, block, 1, Format::MF16_Q, 8, false);    // wide tile
        run_case(Format::MF16_Q, Format::MF16_Q, 33, 37, 3000, block, 0, Format::MF16_Q, 8, false);
    }
    run_case(Format::MF8_Q, Format::MF8_Q, 4, 2, 0, 0, 0, Format::MF8_Q, 0, true);                    // K = 0
    // 3b2. 9..16 vectors (unblocked GEMV kernel), tails
    for (Format fa : {Format::MF4_Q, Format::MF6_U, Format::MF6_Q, Format::MF8_Q})
        for (size_t N : {9, 12, 16}) for (size_t K : {32, 100, 1000, 4096}) for (int mode : {0, 1, 3}) {
            run_case(fa, Format::MF8_Q, 37, N, K, 0, mode, Format::MF16_Q, 3, mode == 0);
            run_case(fa, Format::MF6_U, 130, N, K, 0, mode, Format::MF8_Q, 0, false);
        }
    // 3c. prepared-tile kernels (N >= 64): all narrow pairs, blocked and unblocked, tails, odd block sizes
    for (Format fa : {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U})
        for (Format fb : {Format::MF4_Q, Format::MF6_U, Format::MF6_Q, Format::MF8_Q, Format::MF8_U}) {
            for (int block : {0, 32, 64, 96, 128, 256}) for (int mode : {0, 1, 3}) {
                const size_t K = block == 96 ? 288 : block ? 512 : 160;
                run_case(fa, fb, 70, 70, K + (block ? 0 : 5), block, mode, Format::MF16_Q, 3, mode == 0);
                run_case(fa, fb, 130, 131, K, block, mode, Format::MF8_Q, 1, false);
            }
            run_case(fa, fb, 70, 75, 3000, 0, 1, Format::MF16_Q, 6, false);        // split-K, extremes
            run_case(fa, fb, 70, 75, 4096, 32, 0, Format::MF16_Q, 3, false);
            run_case(fa, fb, 70, 75, 4096, 128, 3, Format::MF16_Q, 3, false);
        }
    printf("section 3 done: %d cases, %d failures\n", cases, fails);
    // 4. empty operands (M = 0 or N = 0) launch nothing and raise no error
    for (int empty : {0, 1}) {
        Tensor A = make(empty ? 0 : 5, 64, Format::MF8_U, 0, 0, 0), B = make(empty ? 5 : 0, 64, Format::MF4_U, 0, 0, 0);
        DeviceTensor dA(A), dB(B);
        cuda::OutSpec o; o.kind = 0; o.dst = Format::MF8_U; o.ptr = nullptr;
        cuda::gemm_out(dA, dB, o);
        cuda::gemv_try(dA, dB, o);
        MF_CUDA_CHECK(cudaDeviceSynchronize());
        ++cases;
    }
    printf("section 4 done: %d cases, %d failures\n", cases, fails);
    // 5. cancellation to exact zero and the sign of zero
    {
        Tensor A(2, 64, Format::MF8_Q), B(3, 64, Format::MF8_Q);
        for (size_t i = 0; i < 64; ++i) { A.set(i, 0x30); A.set(64 + i, 0x80); }       // +1 row, -0 row
        for (size_t i = 0; i < 64; ++i) { B.set(i, i < 32 ? 0x30 : 0xB0); B.set(64 + i, 0x00); B.set(128 + i, 0x30); }
        DeviceTensor dA(A), dB(B);
        Options o; o.beta = Scalar(0);
        Tensor want = ref::gemm(A, B, o), got = cuda::gemm(dA, dB);
        CHECK(same(got, want), "zero sign");
        ++cases;
    }
    printf("%s: %d cases, %d failures\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
}
