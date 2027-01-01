// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The functions of kernels/reference (exp2, exp, log2, pow, divide, sqrt,
// rsqrt, sigmoid, SiLU, tanh, GELU, SwiGLU, softmax, RMSNorm) against the
// double of libm on the exact decoded inputs. The library computes in lattice
// integers and 32-bit words, with no floating-point type; only this test uses
// double. The error of an output element is measured in units u of its block:
// the value of a code step of the scale byte, (8 + i) 2^x 2^(ko - 16). The
// rounding to a node is at most half a step (one below the knee of MF16, two
// above it), so the bound on the error of the algorithm together with the
// rounding is 1.4 u. The test also counts the codes that differ from the
// correctly rounded result, and checks the pair (MF16x2-A) of every case: its
// hi plane is the MF16-A result and hi + lo is within a small part of u of the
// exact value.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "kernels/reference/activations.hpp"
#include "kernels/reference/functions.hpp"
#include "kernels/reference/roots.hpp"
#include "kernels/reference/sigmoid.hpp"
#include "mf/encode.hpp"

namespace ref = mf::reference;

namespace {

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0;

void Check(bool ok, const char* what, double a = 0, double b = 0) {
  ++cases;
  if (!ok && ++fails <= 20) std::printf("FAIL %s (%g vs %g)\n", what, a, b);
}

// A real number m 2^e: the results of exp2 reach 2^16000, beyond the range of
// double.
struct Real {
  double m;
  int e;
};

// Returns 2^z.
Real Exp2Of(double z) {
  const double k = std::floor(z);
  return {std::exp2(z - k), int(k)};
}

// Returns the value `v` of libm as a Real when it is a normal number of double
// (it is exact on the exact cases, where a power of two or a square is a tie of
// the output grid), `beyond` otherwise.
Real InRange(double v, const Real& beyond) {
  return std::isnormal(v) ? Real{v, 0} : beyond;
}

// Returns the number of a Real: its 64 bits of mantissa, left-aligned.
ref::detail::Number NumberOfReal(const Real& r) {
  if (r.m == 0) return {0, 0, false};
  int exponent = 0;
  const double f = std::frexp(std::fabs(r.m), &exponent);
  return {uint64_t(std::ldexp(f, 64)), exponent + r.e - 64, r.m < 0};
}

// Returns the value of r in units of 2^unit_exponent (inf or 0 beyond the
// range).
double Scaled(const Real& r, int unit_exponent) {
  return std::ldexp(r.m, r.e - unit_exponent);
}

// An element of a result: its value and the unit of its block, mu 2^e.
struct Element {
  Real value;
  Real unit;
};

// The MF16-A buffers of a result.
struct Result {
  size_t rows, cols;
  std::vector<uint16_t> codes;
  std::vector<uint8_t> scales;
  int ko = 0;
  Result(size_t r, size_t c)
      : rows(r),
        cols(c),
        codes(r * mf::Mf16aYstride(c)),
        scales(r * mf::Mf16aSstride(c)) {}
  mf::Out MakeOut() {
    mf::Out o;
    o.code = codes.data();
    o.scale = scales.data();
    o.ystride = mf::Mf16aYstride(cols);
    o.sstride = mf::Mf16aSstride(cols);
    return o;
  }
  // Returns element (n, m) and the unit of its block.
  [[nodiscard]] Element At(size_t n, size_t m) const {
    const uint8_t byte = scales[n * mf::Mf16aSstride(cols) + m / 32];
    const int exponent = ((byte >> 3) & 15) + ko - 16;
    const double mu = double(8 + (byte & 7));
    const uint16_t code = codes[n * mf::Mf16aYstride(cols) + m];
    const double k = double(mf::Mf16K(code & 0x7FFFu)) * mu;
    return {{(code & 0x8000u) != 0 ? -k : k, exponent}, {mu, exponent}};
  }
};

// The two planes of a result of MF16x2-A: hi at the scale ko, lo at ko - 15.
struct PairResult {
  Result hi, lo;
  PairResult(size_t r, size_t c) : hi(r, c), lo(r, c) {}
  ref::PairOut MakeOut() { return {hi.MakeOut(), lo.MakeOut()}; }
  void SetScale(int ko) {
    hi.ko = ko;
    lo.ko = ko - ref::kPairShift;
  }
};

// The exact decoded inputs of a tensor of floats encoded as MF-A.
struct Input {
  std::vector<uint8_t> bytes;
  mf::ActView view;
  std::vector<double> x;
  Input(const std::vector<float>& values, size_t rows, size_t cols,
        int width = 16)
      : bytes(width == 16 ? mf::EncodeMf16a(values.data(), rows, cols)
                          : mf::EncodeMf8a(values.data(), rows, cols)),
        view(mf::ParseAct(bytes.data(), bytes.size())),
        x(rows * cols) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t n = 0; n < rows; ++n) {
      for (size_t m = 0; m < cols; ++m) {
        const ref::ElementValue e = ref::ElementOf(view, n, m);
        x[n * cols + m] =
            std::ldexp(double(e.integer), e.x + view.kx - ref::Fraction(width));
      }
    }
  }
};

// The relative distance from the middle of two nodes within which the exact
// value may lie for a chain to round to the other node: a little above its
// error (2^-29).
constexpr double kTieTolerance = 1.0 / (1 << 28);

struct Errors {
  double worst = 0;
  // `differ` are the codes that are not those of the correctly rounded result,
  // `not_ties` of them are not next to the middle of the two nodes.
  size_t above_half = 0, differ = 0, not_ties = 0, total = 0;
};

// Returns the correctly rounded result: the exact values `want` rounded by the
// rule of the output with the scale of `r`; an element out of the domain
// (`valid` is 0) is zero.
Result Oracle(const std::vector<Real>& want, const std::vector<char>& valid,
              const Result& r) {
  std::vector<ref::detail::Number> numbers(want.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < numbers.size(); ++i) {
    numbers[i] = valid[i] != 0 ? NumberOfReal(want[i])
                               : ref::detail::Number{0, 0, false};
  }
  Result oracle(r.rows, r.cols);
  oracle.ko = r.ko;
  ref::detail::RoundAll(numbers, r.rows, r.cols, r.ko, oracle.MakeOut());
  return oracle;
}

// Measures the error of `r` against the exact values in units u, and counts the
// elements whose code is not that of the correctly rounded result (the blocks
// with an argument out of the domain are not counted), and among them those
// whose exact value is farther than `tolerance` (relative) from the middle of
// the two nodes.
Errors Measure(const std::vector<Real>& want, const std::vector<char>& valid,
               const Result& r, const Result& oracle,
               double tolerance = kTieTolerance) {
  double worst = 0;
  size_t above_half = 0, differ = 0, not_ties = 0, total = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : worst) \
    reduction(+ : above_half, differ, not_ties, total)
#endif
  for (size_t n = 0; n < r.rows; ++n) {
    for (size_t b = 0; b * 32 < r.cols; ++b) {
      bool outside = false;
      for (size_t m = b * 32; m < b * 32 + 32; ++m)
        outside |= valid[n * r.cols + m] == 0;
      if (outside) continue;
      for (size_t m = b * 32; m < b * 32 + 32; ++m) {
        const Element got = r.At(n, m);
        const int ue = got.unit.e;
        const double error = std::fabs(Scaled(got.value, ue) -
                                       Scaled(want[n * r.cols + m], ue)) /
                             got.unit.m;
        worst = std::max(worst, error);
        above_half += error > 0.8;
        const size_t index = n * mf::Mf16aYstride(r.cols) + m;
        if (r.codes[index] != oracle.codes[index]) {
          ++differ;
          const double exact = Scaled(want[n * r.cols + m], ue);
          const double middle =
              (Scaled(got.value, ue) + Scaled(oracle.At(n, m).value, ue)) / 2;
          not_ties += std::fabs(exact - middle) > tolerance * std::fabs(exact);
        }
        ++total;
      }
    }
  }
  Errors e;
  e.worst = worst;
  e.above_half = above_half;
  e.differ = differ;
  e.not_ties = not_ties;
  e.total = total;
  return e;
}

// Returns the largest error of the pair against the exact values in units u of
// its hi plane.
double MeasurePair(const std::vector<Real>& want,
                   const std::vector<char>& valid, const PairResult& p) {
  double worst = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : worst)
#endif
  for (size_t n = 0; n < p.hi.rows; ++n) {
    for (size_t b = 0; b * 32 < p.hi.cols; ++b) {
      bool outside = false;
      for (size_t m = b * 32; m < b * 32 + 32; ++m)
        outside |= valid[n * p.hi.cols + m] == 0;
      if (outside) continue;
      for (size_t m = b * 32; m < b * 32 + 32; ++m) {
        const Element hi = p.hi.At(n, m), lo = p.lo.At(n, m);
        const int ue = hi.unit.e;
        const double error =
            std::fabs(Scaled(hi.value, ue) + Scaled(lo.value, ue) -
                      Scaled(want[n * p.hi.cols + m], ue)) /
            hi.unit.m;
        worst = std::max(worst, error);
      }
    }
  }
  return worst;
}

void Report(const char* name, const Errors& e, double pair_worst) {
  const double total = double(std::max<size_t>(e.total, 1));
  std::printf(
      "%-40s %6zu codes, worst %.3f u, above 0.8 u: %5.2f %%, differs from "
      "the correctly rounded: %.4f %%, pair worst %.5f u\n",
      name, e.total, e.worst, 100.0 * double(e.above_half) / total,
      100.0 * double(e.differ) / total, pair_worst);
}

using Draw = std::function<std::vector<float>(std::mt19937&, size_t)>;

// Returns a float, clamped to the range where exp of it is finite.
float Finite(double d) { return float(std::clamp(d, -80.0, 80.0)); }

// Returns the generator of d = f(normal(mean, sigma)) per element.
Draw Normal(double mean, double sigma, bool exponential = false) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(mean, sigma);
    std::vector<float> v(count);
    for (float& x : v) {
      const double d = normal(g);
      x = exponential ? float(std::exp(std::clamp(d, -80.0, 80.0))) : float(d);
    }
    return v;
  };
}

// Returns the generator of uniform values in [low, high).
Draw Uniform(double low, double high) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_real_distribution<double> u(low, high);
    std::vector<float> v(count);
    std::ranges::generate(v, [&] { return float(u(g)); });
    return v;
  };
}

// Returns the generator of heavy tails: a Student t with 2 degrees of freedom
// times `scale` (exponentiated when `exponential`).
Draw HeavyTail(double scale, bool exponential) {
  return [=](std::mt19937& g, size_t count) {
    std::student_t_distribution<double> t(2);
    std::vector<float> v(count);
    for (float& x : v) {
      const double d = scale * t(g);
      x = exponential ? float(std::exp(std::clamp(d, -80.0, 80.0))) : Finite(d);
    }
    return v;
  };
}

// Returns the generator of blocks of 32 with one outlier of the size `outlier`
// among values of the size `body`: the scale of a block is set by the outlier.
Draw Outliers(double body, double outlier, bool exponential) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, body);
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
      double d = normal(g);
      if (i % 32 == g() % 32) d = (g() & 1 ? 1 : -1) * outlier;
      v[i] =
          exponential ? float(std::exp(std::clamp(d, -80.0, 80.0))) : Finite(d);
    }
    return v;
  };
}

// Returns the generator of blocks whose own scale is 10^U(low, high).
Draw BlockScales(double low, double high, bool exponential) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_real_distribution<double> exponent(low, high);
    std::normal_distribution<double> normal(0, 1);
    std::vector<float> v(count);
    double scale = 1;
    for (size_t i = 0; i < count; ++i) {
      if (i % 32 == 0) scale = std::pow(10.0, exponent(g));
      const double d = scale * normal(g);
      v[i] =
          exponential ? float(std::exp(std::clamp(d, -80.0, 80.0))) : Finite(d);
    }
    return v;
  };
}

// Returns the generator of integers in [-n, n] (for exp2) or of 2^i (log2).
Draw Integers(int n, bool powers) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_int_distribution<int> u(-n, n);
    std::vector<float> v(count);
    std::ranges::generate(
        v, [&] { return powers ? std::ldexp(1.0f, u(g)) : float(u(g)); });
    return v;
  };
}

// Returns the generator of the perfect squares i^2, i = 1 .. n: the roots are
// integers and the exact result is an integer.
Draw Squares(int n) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_int_distribution<int> u(1, n);
    std::vector<float> v(count);
    std::ranges::generate(v, [&] { return float(u(g) * u(g)); });
    return v;
  };
}

// Returns the generator of 2^i (1 + e) with e uniform in +/- `spread`: the
// arguments next to a power of two, where log2 is next to an integer.
Draw NearPowers(int n, double spread) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_int_distribution<int> u(-n, n);
    std::uniform_real_distribution<double> e(-spread, spread);
    std::vector<float> v(count);
    std::ranges::generate(v,
                          [&] { return float(std::ldexp(1.0 + e(g), u(g))); });
    return v;
  };
}

// Returns the generator of normal values with a share `zeros` of zeros and a
// share `negatives` of negative values (exp of the normal otherwise).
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

// Returns the generator of a constant.
Draw Repeat(float value) {
  return [=](std::mt19937&, size_t count) {
    return std::vector<float>(count, value);
  };
}

enum class Function : uint8_t {
  kExp2,
  kLog2,
  kExp,
  kPow,
  kDivide,
  kSqrt,
  kRsqrt,
  kSigmoid,
  kSilu,
  kTanh,
  kGelu,
  kSwiGlu,
  kSoftmax,
  kRmsNorm
};

const char* NameOf(Function f) {
  static const char* const kNames[] = {
      "exp2 ",    "log2 ", "exp ",  "pow ",  "divide ", "sqrt ",    "rsqrt ",
      "sigmoid ", "silu ", "tanh ", "gelu ", "swiglu ", "softmax ", "rmsnorm "};
  return kNames[int(f)];
}

// Returns whether the function takes a second tensor (the power, the divisor,
// the up projection).
bool TakesSecond(Function f) {
  return f == Function::kPow || f == Function::kDivide ||
         f == Function::kSwiGlu;
}

struct Case {
  const char* name;
  Draw draw;  // The argument (the base of pow).
  Draw second =
      nullptr;  // The power, the divisor, the up projection, the gain.
  // The codes that may differ from the correctly rounded ones, per 10^4.
  size_t per_10000 = 1;
  // The largest error of the pair, in units u of its hi plane.
  double pair_bound = 1.0 / 2048;
  // The relative distance from the middle of two nodes within which a code may
  // differ from the correctly rounded one (pow: the error grows with |z|).
  double tie_tolerance = kTieTolerance;
};

// The epsilon of RMSNorm: 10737 2^-30, about 1e-5.
constexpr ref::Epsilon kEpsilon = {10737, -30};

// Computes the reference values of a function in double on the exact inputs:
// `want`, and `valid` (0 for an argument out of the domain, where the block is
// not counted); returns the flags the function must set.
unsigned Reference(Function function, const Input& in, const Input& in2,
                   const Input& gain, std::vector<Real>* want,
                   std::vector<char>* valid) {
  const double scale = 2 * std::sqrt(2 / std::numbers::pi);
  unsigned expected = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : expected)
#endif
  for (size_t i = 0; i < in.x.size(); ++i) {
    const double x = in.x[i], y = in2.x[i];
    Real& w = (*want)[i];
    char& ok = (*valid)[i];
    switch (function) {
      case Function::kExp2:
        w = InRange(std::exp2(x), Exp2Of(x));
        break;
      case Function::kExp:
        w = InRange(std::exp(x), Exp2Of(x * std::numbers::log2e));
        break;
      case Function::kLog2:
        ok = static_cast<char>(x > 0);
        if (x > 0) w = {std::log2(x), 0};
        if (x == 0) expected |= ref::kSaturated;
        if (x < 0) expected |= ref::kInvalid;
        break;
      case Function::kPow:
        if (x < 0) {
          ok = 0;
          expected |= ref::kInvalid;
        } else if (x == 0) {  // 0^y: zero, 1 for y = 0, the largest below.
          w = {y == 0 ? 1.0 : 0.0, 0};
          ok = static_cast<char>(y >= 0);
          if (y < 0) expected |= ref::kSaturated;
        } else {
          w = InRange(std::pow(x, y), Exp2Of(y * std::log2(x)));
        }
        break;
      case Function::kDivide:
        ok = static_cast<char>(y != 0);
        if (y != 0) w = {x / y, 0};
        if (y == 0) expected |= x == 0 ? ref::kInvalid : ref::kSaturated;
        break;
      case Function::kSqrt:
        ok = static_cast<char>(x >= 0);
        if (x >= 0) w = {std::sqrt(x), 0};
        if (x < 0) expected |= ref::kInvalid;
        break;
      case Function::kRsqrt:
        ok = static_cast<char>(x > 0);
        if (x > 0) w = {1 / std::sqrt(x), 0};
        if (x < 0) expected |= ref::kInvalid;
        if (x == 0) expected |= ref::kSaturated;
        break;
      case Function::kSigmoid:
        w = {1 / (1 + std::exp(-x)), 0};
        break;
      case Function::kSilu:
        w = {x / (1 + std::exp(-x)), 0};
        break;
      case Function::kTanh:
        w = {std::tanh(x), 0};
        break;
      case Function::kGelu:
        w = {x / (1 + std::exp(-scale * (x + 0.044715 * x * x * x))), 0};
        break;
      case Function::kSwiGlu:
        w = {x / (1 + std::exp(-x)) * y, 0};
        break;
      case Function::kSoftmax:
      case Function::kRmsNorm:
        break;
    }
  }
  const size_t rows = in.view.rows, cols = in.view.cols;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < rows; ++n) {
    Real* row = &(*want)[n * cols];
    const double* x = &in.x[n * cols];
    if (function == Function::kSoftmax) {
      double largest = x[0], sum = 0;
      for (size_t m = 1; m < cols; ++m) largest = std::max(largest, x[m]);
      for (size_t m = 0; m < cols; ++m) sum += std::exp(x[m] - largest);
      for (size_t m = 0; m < cols; ++m)
        row[m] = {std::exp(x[m] - largest) / sum, 0};
    } else if (function == Function::kRmsNorm) {
      double squares = 0;
      for (size_t m = 0; m < cols; ++m) squares += x[m] * x[m];
      const double eps =
          std::ldexp(double(kEpsilon.mantissa), kEpsilon.exponent);
      const double factor = 1 / std::sqrt(squares / double(cols) + eps);
      for (size_t m = 0; m < cols; ++m) row[m] = {x[m] * gain.x[m] * factor, 0};
    }
  }
  return expected;
}

// Runs a function on the arguments into `out` (MF16-A or a pair) with the
// output scale 2^ko and returns the flags.
template <class Target>
unsigned Apply(Function function, const Input& in, const Input& in2,
               const Input& gain, int ko, const Target& out, int* scale) {
  switch (function) {
    case Function::kExp2:
      return ref::Exp2(in.view, ko, out, scale);
    case Function::kLog2:
      return ref::Log2(in.view, ko, out, scale);
    case Function::kExp:
      return ref::Exp(in.view, ko, out, scale);
    case Function::kPow:
      return ref::Pow(in.view, in2.view, ko, out, scale);
    case Function::kDivide:
      return ref::Divide(in.view, in2.view, ko, out, scale);
    case Function::kSqrt:
      return ref::Sqrt(in.view, ko, out, scale);
    case Function::kRsqrt:
      return ref::Rsqrt(in.view, ko, out, scale);
    case Function::kSigmoid:
      return ref::Sigmoid(in.view, ko, out, scale);
    case Function::kSilu:
      return ref::Silu(in.view, ko, out, scale);
    case Function::kTanh:
      return ref::Tanh(in.view, ko, out, scale);
    case Function::kGelu:
      return ref::Gelu(in.view, ko, out, scale);
    case Function::kSwiGlu:
      return ref::SwiGlu(in.view, in2.view, ko, out, scale);
    case Function::kSoftmax:
      return ref::Softmax(in.view, ko, out, scale);
    case Function::kRmsNorm:
      return ref::RmsNorm(in.view, gain.view, kEpsilon, ko, out, scale);
  }
  return 0;
}

// Writes a case to the file `path` (a FIFO or a file, opened once): the name,
// the scale, the shape and the flags of a second tensor and of a gain, then as
// float64 the exact inputs, our decoded outputs, the correctly rounded ones,
// the unit of the block of every output, 1 where the block is in the domain,
// the exact values and the values of the pair (hi + lo) of the same function
// (the comparison with the float32 functions of PyTorch reads it).
void Dump(const char* path, const char* name, const Input& in,
          const Input* second, const Input* gain,
          const std::vector<char>& valid, const Result& r, const Result& oracle,
          const std::vector<Real>& want, const PairResult& pair) {
  // Closed by the exit of the test.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  static std::FILE* f = std::fopen(path, "wb");
  if (f == nullptr) return;
  const size_t count = in.x.size();
  std::vector<double> output(count), reference(count), unit_of(count),
      counted(count), exact(count), paired(count);
  for (size_t n = 0; n < r.rows; ++n) {
    for (size_t m = 0; m < r.cols; ++m) {
      const size_t i = n * r.cols + m;
      const Element got = r.At(n, m);
      output[i] = std::ldexp(got.value.m, got.value.e);
      unit_of[i] = std::ldexp(got.unit.m, got.unit.e);
      const Element ideal = oracle.At(n, m);
      reference[i] = std::ldexp(ideal.value.m, ideal.value.e);
      bool inside = true;
      for (size_t k = m / 32 * 32; k < m / 32 * 32 + 32; ++k)
        inside &= valid[n * r.cols + k] != 0;
      counted[i] = inside ? 1 : 0;
      exact[i] = std::ldexp(want[i].m, want[i].e);
      const Element hi = pair.hi.At(n, m), lo = pair.lo.At(n, m);
      paired[i] = std::ldexp(hi.value.m, hi.value.e) +
                  std::ldexp(lo.value.m, lo.value.e);
    }
  }
  const auto write = [&](const std::vector<double>& v) {
    (void)std::fwrite(v.data(), sizeof(double), v.size(), f);
  };
  (void)std::fprintf(f, "%s %d %zu %zu %d %d\n", name, r.ko, r.rows, r.cols,
                     second != nullptr, gain != nullptr);
  write(in.x);
  if (second != nullptr) write(second->x);
  if (gain != nullptr) write(gain->x);
  write(output);
  write(reference);
  write(unit_of);
  write(counted);
  write(exact);
  write(paired);
  (void)std::fflush(f);
}

// Runs a function on the arguments of a case encoded as MF-A of `width` bits,
// and checks the error, the codes against the oracle, the flags and the pair.
void Run(Function function, const Case& c, int width, std::mt19937& g,
         const char* dump) {
  constexpr size_t kRows = 512, kCols = 256, kCount = kRows * kCols;
  const Input in(c.draw(g, kCount), kRows, kCols, width);
  std::optional<Input> second;  // The power, the divisor, the up projection.
  if (TakesSecond(function))
    second.emplace(c.second(g, kCount), kRows, kCols, width);
  const Input& in2 = second ? *second : in;
  const bool rms = function == Function::kRmsNorm;
  const Input gain(rms ? c.second(g, kCols) : std::vector<float>(kCols), 1,
                   kCols, width);
  Result r(kRows, kCols);
  const unsigned flags =
      Apply(function, in, in2, gain, ref::kAutoOutputScale, r.MakeOut(), &r.ko);
  std::vector<Real> want(kCount, Real{0, 0});
  std::vector<char> valid(kCount, 1);
  const unsigned expected = Reference(function, in, in2, gain, &want, &valid);
  const std::string name =
      std::string(NameOf(function)) + c.name + (width == 8 ? " (MF8-A)" : "");
  const Result oracle = Oracle(want, valid, r);
  const Errors e = Measure(want, valid, r, oracle, c.tie_tolerance);
  // The pair at the scale of the MF16-A result.
  PairResult pair(kRows, kCols);
  pair.SetScale(r.ko);
  const unsigned pair_flags =
      Apply(function, in, in2, gain, r.ko, pair.MakeOut(), nullptr);
  const double pair_worst = MeasurePair(want, valid, pair);
  Report(name.c_str(), e, pair_worst);
  // A case of 16 bits has blocks in the domain; one of 8 bits may not (a block
  // of MF8-A holds a range of 2^11 only, and a smaller value is a zero).
  Check(e.total > 0 || width == 8, (name + ": no block in the domain").c_str(),
        0, 0);
  Check(e.worst < 1.4, name.c_str(), e.worst, 1.4);
  // At most `per_10000` codes of 10^4 differ from the correctly rounded ones,
  // and each of them is a tie within the error of the chain.
  Check(e.differ * 10000 <= e.total * c.per_10000,
        (name + ": codes differ from the oracle").c_str(), double(e.differ),
        double(e.total));
  Check(e.not_ties == 0, (name + ": a code differs away from a tie").c_str(),
        double(e.not_ties), double(e.differ));
  Check(flags == expected, (name + ": flags").c_str(), flags, expected);
  // The hi plane of the pair is the MF16-A result, and the pair is closer to
  // the exact value than a part of u.
  Check(pair.hi.codes == r.codes && pair.hi.scales == r.scales,
        (name + ": hi is the MF16-A result").c_str(), 0, 0);
  Check(pair_flags == flags, (name + ": flags of the pair").c_str(), pair_flags,
        flags);
  Check(pair_worst < c.pair_bound, (name + ": error of the pair").c_str(),
        pair_worst, c.pair_bound);
  if (dump != nullptr && width == 16) {
    // <function>-<number>-<case>, the case with the signs of a path replaced.
    std::string file = NameOf(function);
    file.pop_back();
    file += "-" + std::to_string(cases) + "-";
    for (const char* s = c.name; *s != 0; ++s) {
      file += std::isalnum(static_cast<unsigned char>(*s)) ? *s : '_';
    }
    Dump(dump, file.c_str(), in, second ? &*second : nullptr,
         rms ? &gain : nullptr, valid, r, oracle, want, pair);
  }
}

// Checks the rounding of RoundAll (a block of numbers at different exponents
// into MF16-A) against Mf16aEncode on the exact integers of the same numbers.
void CheckRounding(std::mt19937& g) {
  constexpr size_t kCount = 32;
  for (int trial = 0; trial < 20000; ++trial) {
    ref::detail::Number numbers[kCount];
    int base = 1000;
    const int top = int(g() % 60) - 30;
    for (ref::detail::Number& number : numbers) {
      const bool half = (g() & 3) == 0;  // A 32-bit mantissa or a full one.
      uint64_t magnitude = (uint64_t{g()} << 32 | uint32_t(g())) | (1ull << 63);
      if (half) magnitude &= ~0xFFFFFFFFull;
      if ((g() & 15) == 0) magnitude = 0;
      const int exponent = top - int(g() % 50) - 64;
      number = {magnitude, exponent, (g() & 1) != 0 && magnitude != 0};
      if (magnitude != 0) base = std::min(base, exponent);
    }
    if (base == 1000) continue;
    std::vector<mf::i128> exact(kCount);
    for (size_t k = 0; k < kCount; ++k) {
      const mf::i128 value = numbers[k].magnitude == 0
                                 ? mf::i128(0)
                                 : mf::i128(numbers[k].magnitude)
                                       << (numbers[k].exponent - base);
      exact[k] = numbers[k].negative ? -value : value;
    }
    const int ko = top - 18 + int(g() % 13) - 4;  // Saturating to underflowing.
    Result want(1, kCount), got(1, kCount);
    mf::Mf16aEncode(exact.data(), kCount, 1, base + 13 - ko, want.MakeOut());
    ref::detail::RoundAll(
        std::vector<ref::detail::Number>(numbers, numbers + kCount), 1, kCount,
        ko, got.MakeOut());
    Check(want.codes == got.codes && want.scales == got.scales,
          "RoundAll against Mf16aEncode", double(trial), double(ko));
  }
}

// Returns the relative error of a number against the exact value `want`.
double RelativeError(const ref::detail::Number& n, double want) {
  const double got = std::ldexp(double(n.magnitude), n.exponent);
  return std::fabs(got - want) / want;
}

// Checks the chains of the quotient and of the roots on every integer below
// 2^20 (the lattice integers of an element are V = K mu < 2^20) and both
// parities of the exponent: the relative error is below 2^-29.5.
void CheckRoots() {
  const double kBound = std::ldexp(1.0, -30) * std::numbers::sqrt2;  // 2^-29.5.
  double worst_rsqrt = 0, worst_sqrt = 0, worst_quotient = 0;
  for (uint32_t v = 1; v < (1u << 20); ++v) {
    for (const int exponent : {0, 1, -7, -8}) {
      const double x = std::ldexp(double(v), exponent);
      worst_rsqrt = std::max(
          worst_rsqrt,
          RelativeError(ref::detail::RsqrtOf(v, exponent), 1 / std::sqrt(x)));
      worst_sqrt = std::max(
          worst_sqrt,
          RelativeError(ref::detail::SqrtOf(v, exponent), std::sqrt(x)));
    }
    for (const uint32_t a : {1u, 3u, (1u << 20) - 1}) {
      worst_quotient =
          std::max(worst_quotient,
                   RelativeError(ref::detail::QuotientOf(a, 0, v, 0, false),
                                 double(a) / double(v)));
    }
  }
  std::printf(
      "roots: worst relative error 2^%.2f (rsqrt), 2^%.2f (sqrt), "
      "2^%.2f (quotient)\n",
      std::log2(worst_rsqrt), std::log2(worst_sqrt), std::log2(worst_quotient));
  Check(worst_rsqrt < kBound, "rsqrt of every integer", worst_rsqrt, kBound);
  Check(worst_sqrt < kBound, "sqrt of every integer", worst_sqrt, kBound);
  Check(worst_quotient < kBound, "quotient by every integer", worst_quotient,
        kBound);
}

// Checks the reciprocal 1 / (1 + f) of every fraction f at the ends and the
// middle of the 512 intervals of its polynomial, and at random: the offset
// stays inside the signed word (it is never below -1/2) and the relative error
// is below 2^-29.5.
void CheckReciprocal(std::mt19937& g) {
  const double kBound = std::ldexp(1.0, -30) * std::numbers::sqrt2;
  std::vector<uint32_t> fractions = {0u, 1u, 0xFFFFFFFFu, 0xFFFFFE00u};
  for (uint32_t j = 0; j < 512; ++j) {
    for (const uint32_t low : {0u, 1u, 0x3FFFFFu, 0x400000u, 0x7FFFFFu}) {
      fractions.push_back((j << 23) | low);
    }
  }
  for (int i = 0; i < 4000000; ++i) fractions.push_back(uint32_t(g()));
  double worst = 0;
  bool inside = true;
  for (const uint32_t f : fractions) {
    const int32_t u = ref::detail::ReciprocalOffset(f);
    const double exact = 1.0 / (1.0 + std::ldexp(double(f), -32));
    const double got = 1.0 + std::ldexp(double(u), -32);
    inside &= got > 0.4999999 && got <= 1.0000001;
    worst = std::max(worst, std::fabs(got - exact) / exact);
  }
  std::printf("reciprocal: worst relative error 2^%.2f\n", std::log2(worst));
  Check(inside, "the reciprocal stays in [1/2, 1]", 0, 0);
  Check(worst < kBound, "reciprocal of every fraction", worst, kBound);
}

// Checks the same SwiGLU as one chain and as two operations (Silu, then Mul
// with up, the output of Silu read as the MF16-A input of Mul): the chain
// rounds once, so it is no farther from the exact value and differs from the
// correctly rounded result in fewer codes.
void CheckFusion(std::mt19937& g) {
  constexpr size_t kRows = 256, kCols = 256, kCount = kRows * kCols;
  const Input gate(Normal(0, 1)(g, kCount), kRows, kCols);
  const Input up(Normal(0, 1)(g, kCount), kRows, kCols);
  Result fused(kRows, kCols), silu(kRows, kCols), separate(kRows, kCols);
  ref::SwiGlu(gate.view, up.view, ref::kAutoOutputScale, fused.MakeOut(),
              &fused.ko);
  ref::Silu(gate.view, ref::kAutoOutputScale, silu.MakeOut(), &silu.ko);
  std::vector<double> values(kCount);
  for (size_t n = 0; n < kRows; ++n) {
    for (size_t m = 0; m < kCols; ++m) {
      const Element e = silu.At(n, m);
      values[n * kCols + m] = std::ldexp(e.value.m, e.value.e);
    }
  }
  const std::vector<uint8_t> bytes =
      mf::EncodeMf16a(values.data(), kRows, kCols, silu.ko);
  const mf::ActView silu_view = mf::ParseAct(bytes.data(), bytes.size());
  ref::Mul(silu_view, up.view, fused.ko, separate.MakeOut());
  separate.ko = fused.ko;
  std::vector<Real> want(kCount);
  const std::vector<char> valid(kCount, 1);
  for (size_t i = 0; i < kCount; ++i) {
    want[i] = {gate.x[i] / (1 + std::exp(-gate.x[i])) * up.x[i], 0};
  }
  const Result oracle = Oracle(want, valid, fused);
  const Errors chain = Measure(want, valid, fused, oracle);
  const Errors two = Measure(want, valid, separate, oracle);
  Report("swiglu as one chain", chain, 0);
  Report("swiglu as Silu, then Mul", two, 0);
  Check(chain.worst <= two.worst, "swiglu: the chain is no farther",
        chain.worst, two.worst);
  Check(chain.differ <= two.differ, "swiglu: the chain differs in fewer codes",
        double(chain.differ), double(two.differ));
}

// Checks the arguments of exp2 beyond its domain: 2^14 and more saturate and
// set the flag, -2^14 and less give zero.
void CheckDomain() {
  std::vector<float> v(32, 0.0f);
  v[0] = 20000;
  v[1] = -20000;
  v[2] = 1;
  v[3] = 3;
  const Input in(v, 1, 32);
  Result r(1, 32);
  const unsigned flags =
      ref::Exp2(in.view, ref::kAutoOutputScale, r.MakeOut(), &r.ko);
  Check(flags == ref::kSaturated, "exp2 beyond the domain: flags", flags,
        ref::kSaturated);
  Check((r.codes[0] & 0x7FFF) == 32767, "exp2 of 20000 is the largest value",
        r.codes[0], 32767);
  Check(r.codes[1] == 0, "exp2 of -20000 is zero", r.codes[1], 0);
  // A result of 2^4096 and above inside the domain is a number like any other:
  // with the output scale chosen from the data it is 2^5000, not a saturated
  // value taken against the 2^3 beside it.
  std::vector<float> large(32, 0.0f);
  large[0] = 3;
  large[1] = 5000;
  const Input in_large(large, 1, 32);
  Result r_large(1, 32);
  const unsigned flags_large = ref::Exp2(in_large.view, ref::kAutoOutputScale,
                                         r_large.MakeOut(), &r_large.ko);
  const Element big = r_large.At(0, 1);
  Check(flags_large == 0, "exp2 of 5000: flags", flags_large, 0);
  const double exponent_of_big = std::log2(big.value.m) + big.value.e;
  Check(std::fabs(exponent_of_big - 5000) < 1.0 / 16384,
        "exp2 of 5000 is 2^5000", exponent_of_big, 5000);
  Check(r_large.codes[0] == 0, "exp2 of 3 beside 2^5000 is zero",
        r_large.codes[0], 0);
  // e^x is beyond the domain from x = 2^14 / log2(e), about 11356.
  v[0] = 12000;
  v[1] = -12000;
  const Input in_exp(v, 1, 32);
  Result r_exp(1, 32);
  const unsigned flags_exp =
      ref::Exp(in_exp.view, ref::kAutoOutputScale, r_exp.MakeOut(), &r_exp.ko);
  Check(flags_exp == ref::kSaturated, "exp beyond the domain: flags", flags_exp,
        ref::kSaturated);
  Check((r_exp.codes[0] & 0x7FFF) == 32767, "exp of 12000 is the largest value",
        r_exp.codes[0], 32767);
  Check(r_exp.codes[1] == 0, "exp of -12000 is zero", r_exp.codes[1], 0);
}

}  // namespace

int main(int argc, char** argv) {
  const char* dump =
      argc == 3 && std::string(argv[1]) == "--dump" ? argv[2] : nullptr;
  std::mt19937 g(2026);
  // The arguments below 2^-9 on the grid of MF8-A put 1 + x on a tie of the
  // output grid (the codes of 1 are 2^-15 apart) and e^x is the tie plus
  // x^2 / 2, below 2^-18: more than the 32 bits of the result can tell, so a
  // few more codes may differ by one.
  const std::vector<Case> exp2_cases = {
      {"N(0, 1)", Normal(0, 1)},
      {"N(-3, 2)", Normal(-3, 2)},
      {"N(0, 4)", Normal(0, 4)},
      {"N(2, 0.1)", Normal(2, 0.1)},
      {"N(0, 0.001)", Normal(0, 0.001), nullptr, 3},
      {"N(0, 1e-5)", Normal(0, 1e-5), nullptr, 40},
      {"N(-20, 3)", Normal(-20, 3)},
      {"N(10, 5)", Normal(10, 5)},
      {"N(0, 30)", Normal(0, 30)},
      {"N(0, 300)", Normal(0, 300)},
      // The results of 2^4096 and above (and of 2^-4096 and below) are
      // ordinary numbers of the output scale, not saturated ones.
      {"U(4000, 6000)", Uniform(4000, 6000)},
      {"U(-6000, -4000)", Uniform(-6000, -4000)},
      {"U(-16, 16)", Uniform(-16, 16)},
      {"U(-1, 1)", Uniform(-1, 1)},
      {"U(0, 1)", Uniform(0, 1)},
      {"U(-1e-3, 1e-3)", Uniform(-1e-3, 1e-3)},
      {"integers +-20", Integers(20, false)},
      {"Student t2", HeavyTail(1, false)},
      {"Student t2 x 10", HeavyTail(10, false)},
      {"outliers 0.1 / 12", Outliers(0.1, 12, false)},
      {"outliers 1 / 60", Outliers(1, 60, false)},
      {"block scales 1e-3 .. 10", BlockScales(-3, 1, false)},
  };
  const std::vector<Case> log2_cases = {
      {"exp(N(0, 1))", Normal(0, 1, true)},
      {"exp(N(0, 2))", Normal(0, 2, true)},
      {"exp(N(0, 0.05))", Normal(0, 0.05, true)},
      {"exp(N(0, 0.001))", Normal(0, 0.001, true)},
      {"exp(N(0, 1e-4))", Normal(0, 1e-4, true)},
      {"exp(N(0, 1e-6))", Normal(0, 1e-6, true)},
      {"U(1 - 2^-10, 1 + 2^-10)", Uniform(1 - 1.0 / 1024, 1 + 1.0 / 1024)},
      {"U(0.5, 2)", Uniform(0.5, 2)},
      {"U(0.5, 1)", Uniform(0.5, 1)},
      {"U(1, 2)", Uniform(1, 2)},
      {"exp(N(0, 3))", Normal(0, 3, true)},
      {"exp(N(0, 4))", Normal(0, 4, true)},
      {"exp(N(-20, 1))", Normal(-20, 1, true)},
      {"exp(N(20, 1))", Normal(20, 1, true)},
      {"exp(N(-60, 1.5))", Normal(-60, 1.5, true)},
      {"exp(N(60, 1.5))", Normal(60, 1.5, true)},
      {"U(0, 1)", Uniform(0, 1)},
      {"U(0, 1000)", Uniform(0, 1000)},
      {"U(0.9, 1.1)", Uniform(0.9, 1.1)},
      {"U(0.99, 1.01)", Uniform(0.99, 1.01)},
      {"powers of two", Integers(4, true)},
      {"2^i (1 +- 2^-12)", NearPowers(4, 1.0 / 4096)},
      {"2^i (1 +- 2^-6)", NearPowers(4, 1.0 / 64)},
      {"exp(Student t2)", HeavyTail(1, true)},
      {"exp(outliers 0.1 / 12)", Outliers(0.1, 12, true)},
      {"exp(outliers 1 / 60)", Outliers(1, 60, true)},
      {"exp(block scales)", BlockScales(-3, 1, true)},
      {"2% zeros", Domain(0.02, 0)},
      {"5% negative", Domain(0, 0.05)},
      {"1% zeros, 1% negative", Domain(0.01, 0.01)},
  };
  // The powers: the error of x^y is that of z = y log2(x) times |z|, so the
  // cases are of z from 0 to 40 (and the exact ones); the pair shows it.
  const std::vector<Case> pow_cases = {
      {"exp(N(0, 1)) ^ N(0, 1)", Normal(0, 1, true), Normal(0, 1)},
      {"U(0.5, 2) ^ U(-3, 3)", Uniform(0.5, 2), Uniform(-3, 3)},
      {"U(0.01, 100) ^ 0.5", Uniform(0.01, 100), Repeat(0.5f)},
      {"U(0.01, 100) ^ (1 / 3)", Uniform(0.01, 100), Repeat(1.0f / 3)},
      {"U(0, 10) ^ 2", Uniform(0, 10), Repeat(2)},
      {"U(0, 10) ^ 2.4", Uniform(0, 10), Repeat(2.4f)},
      {"U(0, 10) ^ 0", Uniform(0, 10), Repeat(0)},
      {"exp(N(0, 0.01)) ^ U(-100, 100)", Normal(0, 0.01, true),
       Uniform(-100, 100)},
      {"powers of two ^ integers", Integers(4, true), Integers(6, false)},
      {"U(1, 2) ^ U(0, 40)", Uniform(1, 2), Uniform(0, 40), 1, 1.0 / 64,
       1.0 / (1 << 22)},
      {"exp(N(0, 3)) ^ N(0, 3)", Normal(0, 3, true), Normal(0, 3), 1, 1.0 / 64,
       1.0 / (1 << 22)},
      {"2% zeros, 2% negative ^ N(0, 1)", Domain(0.02, 0.02), Normal(0, 1)},
      {"zeros ^ U(0, 3)", Domain(0.5, 0), Uniform(0, 3)},
  };
  // The operations of a layer. A chain is exact but for its exponential, so
  // the error is that of exp (2^-29), and a few codes in 10^4 may differ.
  // (Sigmoid of an argument below 2^-9 is 1/2 + x/4 less x^3/48 and SiLU is
  // x/2 + x^2/4: a result on a tie of the output grid less a term below the
  // 2^-30 of the chain, which the coarse grid of MF8-A makes common, and which
  // the chain rounds either way. The cases of such arguments allow 16 to 40
  // codes in 10^4, each of them a tie within the error (kTieTolerance); the
  // 16-bit ones pass at 2.)
  const std::vector<Case> activation_cases = {
      {"N(0, 1)", Normal(0, 1), nullptr, 2},
      {"N(0, 3)", Normal(0, 3), nullptr, 2},
      {"N(0, 0.01)", Normal(0, 0.01), nullptr, 30},
      {"N(0, 1e-4)", Normal(0, 1e-4), nullptr, 40},
      {"U(-8, 8)", Uniform(-8, 8), nullptr, 2},
      {"U(-0.3, 0.3)", Uniform(-0.3, 0.3), nullptr, 2},
      {"U(-30, 30)", Uniform(-30, 30), nullptr, 2},
      {"Student t2", HeavyTail(1, false), nullptr, 2},
      {"outliers 0.1 / 12", Outliers(0.1, 12, false), nullptr, 2},
      {"block scales 1e-3 .. 10", BlockScales(-3, 1, false), nullptr, 16},
      {"integers +-20", Integers(20, false), nullptr, 2},
  };
  const std::vector<Case> divide_cases = {
      {"N(0, 1) / N(0, 1)", Normal(0, 1), Normal(0, 1)},
      {"U(0.5, 2) / U(0.5, 2)", Uniform(0.5, 2), Uniform(0.5, 2)},
      {"exp(N(0, 2)) / exp(N(0, 2))", Normal(0, 2, true), Normal(0, 2, true)},
      {"N(0, 1) / 3", Normal(0, 1), Repeat(3)},
      {"1 / U(0.1, 10)", Repeat(1), Uniform(0.1, 10)},
      {"N(0, 1) / integers +-2", Normal(0, 1), Integers(2, false)},
      {"integers / integers", Integers(20, false), Integers(20, false)},
  };
  const std::vector<Case> root_cases = {
      {"exp(N(0, 1))", Normal(0, 1, true)},
      {"exp(N(0, 3))", Normal(0, 3, true)},
      {"U(0, 100)", Uniform(0, 100)},
      {"U(0, 1)", Uniform(0, 1)},
      {"powers of two", Integers(4, true)},
      {"products of integers 1 .. 20", Squares(20)},
      {"2% zeros, 2% negative", Domain(0.02, 0.02)},
      {"block scales", BlockScales(-3, 1, true)},
  };
  const std::vector<Case> swiglu_cases = {
      {"N(0, 1), N(0, 1)", Normal(0, 1), Normal(0, 1), 2},
      {"N(0, 3), N(0, 3)", Normal(0, 3), Normal(0, 3), 2},
      {"U(-8, 8), N(0, 1)", Uniform(-8, 8), Normal(0, 1), 2},
      {"outliers, N(0, 1)", Outliers(0.1, 12, false), Normal(0, 1), 2},
      {"N(0, 1), outliers", Normal(0, 1), Outliers(0.1, 12, false), 2},
      {"N(0, 0.01), N(0, 1)", Normal(0, 0.01), Normal(0, 1), 2},
  };
  const std::vector<Case> row_cases = {
      {"N(0, 1)", Normal(0, 1), nullptr, 2},
      {"N(0, 4)", Normal(0, 4), nullptr, 2},
      {"U(-10, 10)", Uniform(-10, 10), nullptr, 2},
      {"Student t2", HeavyTail(1, false), nullptr, 2},
      {"outliers 0.1 / 12", Outliers(0.1, 12, false), nullptr, 2},
      {"equal values", Repeat(3), nullptr, 2},
  };
  const std::vector<Case> rms_cases = {
      {"N(0, 1), gain N(1, 0.1)", Normal(0, 1), Normal(1, 0.1), 2},
      {"outliers, gain N(1, 0.3)", Outliers(0.1, 12, false), Normal(1, 0.3), 2},
      {"block scales, gain 1", BlockScales(-3, 1, false), Repeat(1), 2},
      {"zeros", Repeat(0), Normal(1, 0.1), 2},
      {"N(0, 1e-3), gain 1", Normal(0, 1e-3), Repeat(1), 2},
  };
  // Up to the edge of the domain of exp2 (|x| below 2^14), where e^x is beyond.
  const Case exp2_edge = {"U(-16000, 16000)", Uniform(-16000, 16000)};
  for (const int width : {16, 8}) {
    Run(Function::kExp2, exp2_edge, width, g, dump);
    for (const Case& c : exp2_cases) {
      Run(Function::kExp2, c, width, g, dump);
      Run(Function::kExp, c, width, g, dump);
    }
    for (const Case& c : log2_cases) Run(Function::kLog2, c, width, g, dump);
    for (const Case& c : pow_cases) Run(Function::kPow, c, width, g, dump);
    for (const Case& c : activation_cases) {
      Run(Function::kSigmoid, c, width, g, dump);
      Run(Function::kSilu, c, width, g, dump);
      Run(Function::kTanh, c, width, g, dump);
      Run(Function::kGelu, c, width, g, dump);
    }
    for (const Case& c : divide_cases)
      Run(Function::kDivide, c, width, g, dump);
    for (const Case& c : root_cases) {
      Run(Function::kSqrt, c, width, g, dump);
      Run(Function::kRsqrt, c, width, g, dump);
    }
    for (const Case& c : swiglu_cases)
      Run(Function::kSwiGlu, c, width, g, dump);
    for (const Case& c : row_cases) Run(Function::kSoftmax, c, width, g, dump);
    for (const Case& c : rms_cases) Run(Function::kRmsNorm, c, width, g, dump);
  }
  CheckRoots();
  CheckReciprocal(g);
  CheckRounding(g);
  CheckFusion(g);
  CheckDomain();
  std::printf("MF functions: %zu checks, %s (%zu failures)\n", cases,
              fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
