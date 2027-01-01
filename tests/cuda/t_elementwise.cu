// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The functions of MF-A tensors on the device (mf::cuda::Apply, RmsNorm)
// against the reference of the host (kernels/reference): the codes and the
// scale bytes of the output, the output scale and the flags must be the same
// bits, for MF16-A and MF8-A operands in every pair, on distributions of every
// kind, at the output scale the function chooses and at others (a scale that
// clips, one that flushes). Run on one device: CUDA_VISIBLE_DEVICES=<id>.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "kernels/reference/activations.hpp"
#include "kernels/reference/functions.hpp"
#include "kernels/reference/roots.hpp"
#include "kernels/reference/sigmoid.hpp"
#include "mf/cuda/codec.hpp"
#include "mf/encode.hpp"

namespace ref = mf::reference;
using mf::Function;

namespace {

using Draw = std::function<std::vector<float>(std::mt19937&, size_t)>;

Draw Normal(double mean, double sigma) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(mean, sigma);
    std::vector<float> v(count);
    for (float& x : v) x = float(normal(g));
    return v;
  };
}

Draw Uniform(double low, double high) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_real_distribution<double> u(low, high);
    std::vector<float> v(count);
    for (float& x : v) x = float(u(g));
    return v;
  };
}

Draw HeavyTail(double scale) {
  return [=](std::mt19937& g, size_t count) {
    std::student_t_distribution<double> t(2);
    std::vector<float> v(count);
    for (float& x : v) x = float(std::clamp(scale * t(g), -1e6, 1e6));
    return v;
  };
}

// Blocks of 32 with one outlier of the size `outlier` among values `body`.
Draw Outliers(double body, double outlier) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, body);
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
      double d = normal(g);
      if (i % 32 == g() % 32) d = (g() & 1 ? 1 : -1) * outlier;
      v[i] = float(d);
    }
    return v;
  };
}

// Blocks whose own scale is 10^U(low, high).
Draw BlockScales(double low, double high) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_real_distribution<double> exponent(low, high);
    std::normal_distribution<double> normal(0, 1);
    std::vector<float> v(count);
    double scale = 1;
    for (size_t i = 0; i < count; ++i) {
      if (i % 32 == 0) scale = std::pow(10.0, exponent(g));
      v[i] = float(scale * normal(g));
    }
    return v;
  };
}

// Positive values (a log-normal) with a share of zeros: the domain of log2,
// sqrt and rsqrt.
Draw Positive(double zeros) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> v(count);
    for (float& x : v) x = u(g) < zeros ? 0.0f : float(std::exp(normal(g)));
    return v;
  };
}

// Values with a share of zeros and of negatives: the domain of every function.
Draw Domain(double zeros, double negatives) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> v(count);
    for (float& x : v) {
      const double p = u(g);
      x = p < zeros               ? 0.0f
          : p < zeros + negatives ? -float(std::exp(normal(g)))
                                  : float(std::exp(normal(g)));
    }
    return v;
  };
}

Draw Integers(int n) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_int_distribution<int> u(-n, n);
    std::vector<float> v(count);
    for (float& x : v) x = float(u(g));
    return v;
  };
}

Draw Repeat(float value) {
  return [=](std::mt19937&, size_t count) {
    return std::vector<float>(count, value);
  };
}

// A tensor on the host and in device memory.
struct Tensor {
  std::vector<uint8_t> bytes;
  mf::ActView view;
  mf::cuda::ActRef device;
  Tensor(const std::vector<float>& values, size_t rows, size_t cols, int width)
      : bytes(width == 16 ? mf::EncodeMf16a(values.data(), rows, cols)
                          : mf::EncodeMf8a(values.data(), rows, cols)),
        view(mf::ParseAct(bytes.data(), bytes.size())) {
    // The rows of the device are those of the view (16-byte rows).
    uint8_t* memory = nullptr;
    const size_t codes = rows * view.stride, scales = rows * view.sstride;
    MF_CUDA_CHECK(cudaMalloc(&memory, codes + scales));
    MF_CUDA_CHECK(
        cudaMemcpy(memory, view.codes, codes, cudaMemcpyHostToDevice));
    MF_CUDA_CHECK(
        cudaMemcpy(memory + codes, view.scale, scales, cudaMemcpyHostToDevice));
    device = {memory, memory + codes, rows, cols, width, view.kx};
  }
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&&) = delete;
  Tensor& operator=(Tensor&&) = delete;
  ~Tensor() { cudaFree(device.codes); }
};

const char* const kNames[] = {"sigmoid", "tanh", "gelu",  "exp2", "exp",
                              "log2",    "sqrt", "rsqrt", "silu", "softmax",
                              "pow",     "div",  "swiglu"};

bool PositiveDomain(Function f) {
  return f == Function::kLog2 || f == Function::kSqrt || f == Function::kRsqrt;
}

// The epsilon of RMSNorm, that of the reference tests.
constexpr ref::Epsilon kEpsilon = {10737, -30};

// The reference of a function, or of RMSNorm (`gain` set).
unsigned Reference(Function function, const Tensor& x, const Tensor& x2,
                   bool rms, int ko, const mf::Out& out, int* scale) {
  if (rms) return ref::RmsNorm(x.view, x2.view, kEpsilon, ko, out, scale);
  switch (function) {
    case Function::kSigmoid:
      return ref::Sigmoid(x.view, ko, out, scale);
    case Function::kTanh:
      return ref::Tanh(x.view, ko, out, scale);
    case Function::kGelu:
      return ref::Gelu(x.view, ko, out, scale);
    case Function::kExp2:
      return ref::Exp2(x.view, ko, out, scale);
    case Function::kExp:
      return ref::Exp(x.view, ko, out, scale);
    case Function::kLog2:
      return ref::Log2(x.view, ko, out, scale);
    case Function::kSqrt:
      return ref::Sqrt(x.view, ko, out, scale);
    case Function::kRsqrt:
      return ref::Rsqrt(x.view, ko, out, scale);
    case Function::kSilu:
      return ref::Silu(x.view, ko, out, scale);
    case Function::kSoftmax:
      return ref::Softmax(x.view, ko, out, scale);
    case Function::kPow:
      return ref::Pow(x.view, x2.view, ko, out, scale);
    case Function::kDivide:
      return ref::Divide(x.view, x2.view, ko, out, scale);
    case Function::kSwiGlu:
      return ref::SwiGlu(x.view, x2.view, ko, out, scale);
  }
  return 0;
}

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0, elements = 0;

// Runs the reference and the device at the output scale `ko` (may be
// kAutoOutputScale) and compares the bytes of the codes and of the scale
// bytes, the scale and the flags; returns the scale of the reference.
int Compare(const std::string& name, Function function, const Tensor& x,
            const Tensor& x2, bool rms, int ko) {
  const size_t rows = x.view.rows, cols = x.view.cols;
  const size_t code_count = rows * mf::Mf16aYstride(cols);
  const size_t scale_count = rows * mf::Mf16aSstride(cols);
  std::vector<uint16_t> want_codes(code_count, 0), got_codes(code_count, 1);
  std::vector<uint8_t> want_scales(scale_count, 0), got_scales(scale_count, 1);
  mf::Out out;
  out.code = want_codes.data();
  out.scale = want_scales.data();
  out.ystride = mf::Mf16aYstride(cols);
  out.sstride = mf::Mf16aSstride(cols);
  int want_scale = 0;
  const unsigned want_flags =
      Reference(function, x, x2, rms, ko, out, &want_scale);
  uint8_t* memory = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&memory, code_count * 2 + scale_count));
  MF_CUDA_CHECK(cudaMemset(memory, 1, code_count * 2 + scale_count));
  mf::cuda::ActRef y{memory, memory + code_count * 2, rows, cols, 16, 0};
  unsigned got_flags = 0;
  if (rms) {
    mf::cuda::RmsNorm(x.device, x2.device, kEpsilon.mantissa, kEpsilon.exponent,
                      y, ko, nullptr);
  } else {
    mf::cuda::Apply(function, x.device, x2.device, y, ko, &got_flags, nullptr);
  }
  MF_CUDA_CHECK(cudaMemcpy(got_codes.data(), y.codes, code_count * 2,
                           cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(cudaMemcpy(got_scales.data(), y.scales, scale_count,
                           cudaMemcpyDeviceToHost));
  cudaFree(memory);
  ++cases;
  elements += rows * cols;
  size_t bad_codes = 0, bad_scales = 0, first = size_t(-1);
  for (size_t i = 0; i < code_count; ++i) {
    if (want_codes[i] != got_codes[i]) {
      if (first == size_t(-1)) first = i;
      ++bad_codes;
    }
  }
  for (size_t i = 0; i < scale_count; ++i)
    bad_scales += want_scales[i] != got_scales[i];
  if (bad_codes != 0 || bad_scales != 0 || want_flags != got_flags ||
      y.kx != want_scale) {
    ++fails;
    std::printf(
        "FAIL %s ko %d: %zu codes and %zu scale bytes differ, flags"
        " %u against %u, scale %d against %d",
        name.c_str(), ko, bad_codes, bad_scales, got_flags, want_flags, y.kx,
        want_scale);
    if (first != size_t(-1)) {
      std::printf(" (first at %zu: want %04x got %04x)", first,
                  want_codes[first], got_codes[first]);
    }
    std::printf("\n");
  }
  return want_scale;
}

// The scale the function chooses, then scales around it.
void CompareScales(const std::string& name, Function function, const Tensor& x,
                   const Tensor& x2, bool rms) {
  const int chosen = Compare(name, function, x, x2, rms, mf::kAutoOutputScale);
  for (const int shift : {-3, -9, 5, 24})
    Compare(name, function, x, x2, rms, chosen + shift);
}

struct Case {
  const char* name;
  Draw draw;
  bool positive;  // The values are positive (or zero): the domain of log2 and
                  // of the roots.
};

}  // namespace

int main() {
  cudaDeviceProp properties{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
  std::printf("device: %s\n", properties.name);

  const Draw positive = Positive(0.1), domain = Domain(0.1, 0.3),
             unit = Normal(0, 1), half = Uniform(0.5, 2);
  const Case distributions[] = {
      {"N(0, 1)", unit, false},
      {"N(0, 0.01)", Normal(0, 0.01), false},
      {"N(0, 1e-4)", Normal(0, 1e-4), false},
      {"U(-8, 8)", Uniform(-8, 8), false},
      {"U(-20000, 20000)", Uniform(-20000, 20000), false},
      {"Student t2", HeavyTail(1), false},
      {"outliers 0.1 / 12", Outliers(0.1, 12), false},
      {"outliers 1 / 5000", Outliers(1, 5000), false},
      {"block scales 1e-3 .. 10", BlockScales(-3, 1), false},
      {"block scales 1e-9 .. 1e4", BlockScales(-9, 4), false},
      {"positive, 10% zeros", positive, true},
      {"U(0.5, 2)", half, true},
      {"10% zeros, 30% negative", domain, false},
      {"integers +-20", Integers(20), false},
      {"all zero", Repeat(0.0f), true},
  };
  std::mt19937 g(2026);
  const size_t kRows = 96, kCols = 1056, kCount = kRows * kCols;
  for (int f = 0; f <= static_cast<int>(Function::kSwiGlu); ++f) {
    const auto function = static_cast<Function>(f);
    if (function == Function::kSoftmax) continue;  // Below, with RMSNorm.
    for (const Case& c : distributions) {
      // The functions of a positive domain take the positive cases, the
      // others every case (the negatives are their domain errors).
      if (PositiveDomain(function) && !c.positive) continue;
      for (const int width : {16, 8}) {
        const Tensor x(c.draw(g, kCount), kRows, kCols, width);
        const std::vector<float> second = (f & 1 ? c.draw : half)(g, kCount);
        for (const int width2 : {16, 8}) {
          const Tensor x2(second, kRows, kCols, width2);
          CompareScales(std::string(kNames[f]) + " " + c.name + " (MF" +
                            std::to_string(width) + "-A, MF" +
                            std::to_string(width2) + "-A)",
                        function, x, x2, false);
          if (!mf::TakesSecond(function)) break;
        }
      }
    }
  }
  // The reductions: short rows, rows of one block of threads and of many, more
  // rows than a grid has blocks along y.
  const struct {
    size_t rows, cols;
  } shapes[] = {{96, 1024}, {700, 96}, {3, 131072}, {9, 2080}, {1, 32}};
  const Case reduction_cases[] = {
      {"N(0, 1)", unit, false},
      {"N(0, 1e-4)", Normal(0, 1e-4), false},
      {"U(-20000, 20000)", Uniform(-20000, 20000), false},
      {"outliers 0.1 / 12", Outliers(0.1, 12), false},
      {"block scales 1e-3 .. 10", BlockScales(-3, 1), false},
      {"block scales 1e-9 .. 1e4", BlockScales(-9, 4), false},
      {"10% zeros, 30% negative", domain, false},
      {"all zero", Repeat(0.0f), true},
  };
  for (const auto& shape : shapes) {
    const size_t rows = shape.rows, cols = shape.cols;
    for (const Case& c : reduction_cases) {
      for (const int width : {16, 8}) {
        const Tensor x(c.draw(g, rows * cols), rows, cols, width);
        const Tensor gain(half(g, cols), 1, cols, width == 16 ? 8 : 16);
        const std::string tail =
            std::string(c.name) + " (MF" + std::to_string(width) + "-A) " +
            std::to_string(rows) + "x" + std::to_string(cols);
        CompareScales("softmax " + tail, Function::kSoftmax, x, x, false);
        CompareScales("rmsnorm " + tail, Function::kSoftmax, x, gain, true);
      }
    }
  }
  std::printf(
      "functions on the device: %zu cases, %zu elements, %s (%zu"
      " failures)\n",
      cases, elements, fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
