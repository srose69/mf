// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Quantizer throughput (Melem/s) on a 4096 x 4096 Gaussian tensor.
#include <chrono>
#include <cstdio>
#include <print>
#include <random>
#include <string>

#include "mf/core/quant.hpp"
using namespace mf::core;
namespace {
double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace
int main() {
  const size_t R = 4096, C = 4096;
  std::vector<float> x(R * C);
  std::mt19937 g(1);
  std::normal_distribution<float> nd(0, 0.02f);
  std::generate(x.begin(), x.end(), [&] { return nd(g); });
  auto run = [&](const char* label, auto f) {
    f();
    double t = Now();
    f();
    t = Now() - t;
    std::println("{:34} {:8.1f} Melem/s", label, double(R * C) / t / 1e6);
  };
  run("quantize MF8-Q (tensor scale)",
      [&] { Quantize(x.data(), R, C, Format::kMF8Q, kAutoScale); });
  run("quantize MF4-Q (tensor scale)",
      [&] { Quantize(x.data(), R, C, Format::kMF4Q, kAutoScale); });
  for (Format f : {Format::kMF4Q, Format::kMF6U, Format::kMF8Q}) {
    run((std::string("blocked ") + Name(f) + " block 32 absmax").c_str(),
        [&] { QuantizeBlocked(x.data(), R, C, f, 32); });
    QuantOptions o;
    o.search = Search::kMse;
    run((std::string("blocked ") + Name(f) + " block 32 mse").c_str(),
        [&] { QuantizeBlocked(x.data(), R, C, f, 32, o); });
  }
  Tensor t = QuantizeBlocked(x.data(), R, C, Format::kMF4Q, 32);
  run("dequantize MF4-Q blocked", [&] { Dequantize(t, x.data()); });
}
