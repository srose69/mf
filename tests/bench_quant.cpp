// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Quantizer throughput (Melem/s) on a 4096 x 4096 Gaussian tensor.
#include <chrono>
#include <cstdio>
#include <random>
#include "../quant.hpp"
using namespace mf;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const size_t R = 4096, C = 4096;
    std::vector<float> x(R * C);
    std::mt19937 g(1); std::normal_distribution<float> nd(0, 0.02f);
    for (auto& v : x) v = nd(g);
    auto run = [&](const char* label, auto f) {
        f(); double t = now(); f(); t = now() - t;
        printf("%-34s %8.1f Melem/s\n", label, double(R * C) / t / 1e6);
    };
    run("quantize MF8-Q (tensor scale)", [&] { quantize(x.data(), R, C, Format::MF8_Q, auto_scale); });
    run("quantize MF4-Q (tensor scale)", [&] { quantize(x.data(), R, C, Format::MF4_Q, auto_scale); });
    for (Format f : {Format::MF4_Q, Format::MF6_U, Format::MF8_Q}) {
        char b[64];
        snprintf(b, sizeof b, "blocked %s block 32 absmax", name(f)); run(b, [&] { quantize_blocked(x.data(), R, C, f, 32); });
        QuantOptions o; o.search = Search::Mse;
        snprintf(b, sizeof b, "blocked %s block 32 mse", name(f)); run(b, [&] { quantize_blocked(x.data(), R, C, f, 32, o); });
    }
    Tensor t = quantize_blocked(x.data(), R, C, Format::MF4_Q, 32);
    run("dequantize MF4-Q blocked", [&] { dequantize(t, x.data()); });
}
