// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The AVX2 SiLU and SwiGLU (kernels/cpu/intel/math/swiglu.hpp) against the
// scalar reference (kernels/reference/sigmoid.hpp): the codes, the scale bytes,
// the padding of the rows and the output scale must be the same bits, for MF8-A
// and MF16-A inputs of every combination, an output scale chosen by the
// function and given ones (below the largest result, where the codes clip,
// and above it, where they vanish), and tensors whose scales make the gate
// reach the range of the reference's fallback (exponent above zero).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "kernels/cpu/intel/math/swiglu.hpp"
#include "kernels/reference/sigmoid.hpp"
#include "mf/encode.hpp"

namespace {

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0;

void Check(bool ok, const std::string& what) {
  ++cases;
  if (!ok && ++fails <= 20) std::printf("FAIL %s\n", what.c_str());
}

using Draw = std::function<std::vector<float>(std::mt19937&, size_t)>;

// Returns the generator of normal values of the deviation `sigma`.
Draw Normal(double sigma) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, sigma);
    std::vector<float> v(count);
    std::ranges::generate(v, [&] { return float(normal(g)); });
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

// Returns the generator of a Student t with 2 degrees of freedom times
// `scale`.
Draw HeavyTail(double scale) {
  return [=](std::mt19937& g, size_t count) {
    std::student_t_distribution<double> t(2);
    std::vector<float> v(count);
    std::ranges::generate(
        v, [&] { return float(std::clamp(scale * t(g), -1e30, 1e30)); });
    return v;
  };
}

// Returns the generator of blocks of 32 with one outlier of the size `outlier`
// among values of the size `body`.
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

// Returns the generator of blocks whose own scale is 10^U(low, high).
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

// Returns the generator of integers in [-n, n].
Draw Integers(int n) {
  return [=](std::mt19937& g, size_t count) {
    std::uniform_int_distribution<int> u(-n, n);
    std::vector<float> v(count);
    std::ranges::generate(v, [&] { return float(u(g)); });
    return v;
  };
}

// Returns the generator of normal values with a share `zeros` of zeros.
Draw WithZeros(double zeros) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> v(count);
    std::ranges::generate(
        v, [&] { return u(g) < zeros ? 0.0f : float(normal(g)); });
    return v;
  };
}

// Returns the generator of a constant.
Draw Repeat(float value) {
  return [=](std::mt19937&, size_t count) {
    return std::vector<float>(count, value);
  };
}

struct Case {
  const char* name;
  Draw gate;
  Draw up;
};

// The MF16-A buffers of a result.
struct Result {
  std::vector<uint16_t> codes;
  std::vector<uint8_t> scales;
  mf::Out out;
  int ko = 0;
  Result(size_t rows, size_t cols)
      : codes(rows * mf::Mf16aYstride(cols), 0x5A5A),
        scales(rows * mf::Mf16aSstride(cols), 0x77) {
    out.code = codes.data();
    out.scale = scales.data();
    out.ystride = mf::Mf16aYstride(cols);
    out.sstride = mf::Mf16aSstride(cols);
  }
};

// Returns the encoding of `values` as MF-A of `width` bits.
std::vector<uint8_t> Encode(const std::vector<float>& values, size_t rows,
                            size_t cols, int width) {
  return width == 16 ? mf::EncodeMf16a(values.data(), rows, cols)
                     : mf::EncodeMf8a(values.data(), rows, cols);
}

// Compares the AVX2 kernel with the reference on one set of tensors, for the
// output scales: the automatic one, and given ones around it.
void Compare(const std::string& name, const mf::ActView& gate,
             const mf::ActView* up) {
  namespace ref = mf::reference;
  const size_t rows = gate.rows, cols = gate.cols;
  Result want(rows, cols);
  if (up != nullptr) {
    ref::SwiGlu(gate, *up, ref::kAutoOutputScale, want.out, &want.ko);
  } else {
    ref::Silu(gate, ref::kAutoOutputScale, want.out, &want.ko);
  }
  for (const int shift : {0, -2, -9, 3, 40, -300, 300}) {
    // The reference at the same output scale.
    const int ko = shift == 0 ? ref::kAutoOutputScale : want.ko + shift;
    Result expected(rows, cols), got(rows, cols);
    if (up != nullptr) {
      ref::SwiGlu(gate, *up, ko, expected.out, &expected.ko);
      mf::intel::SwiGlu(gate, *up, ko, got.out, &got.ko);
    } else {
      ref::Silu(gate, ko, expected.out, &expected.ko);
      mf::intel::Silu(gate, ko, got.out, &got.ko);
    }
    const std::string label =
        name + " ko " + (shift == 0 ? "auto" : std::to_string(shift));
    Check(got.ko == expected.ko, label + ": output scale");
    Check(got.scales == expected.scales, label + ": scale bytes");
    size_t differ = 0;
    for (size_t i = 0; i < got.codes.size(); ++i)
      differ += got.codes[i] != expected.codes[i];
    Check(differ == 0, label + ": codes differ in " + std::to_string(differ));
  }
}

// Runs a case on the widths of the gate and of up.
void Run(const Case& c, size_t rows, size_t cols, std::mt19937& g) {
  const std::vector<float> gate_values = c.gate(g, rows * cols);
  const std::vector<float> up_values = c.up(g, rows * cols);
  for (const int gate_width : {16, 8}) {
    const std::vector<uint8_t> gate_bytes =
        Encode(gate_values, rows, cols, gate_width);
    const mf::ActView gate = mf::ParseAct(gate_bytes.data(), gate_bytes.size());
    Compare(std::string("silu ") + c.name + " w" + std::to_string(gate_width),
            gate, nullptr);
    for (const int up_width : {16, 8}) {
      const std::vector<uint8_t> up_bytes =
          Encode(up_values, rows, cols, up_width);
      const mf::ActView up = mf::ParseAct(up_bytes.data(), up_bytes.size());
      Compare(std::string("swiglu ") + c.name + " w" +
                  std::to_string(gate_width) + "/" + std::to_string(up_width),
              gate, &up);
    }
  }
}

// Applies `vector_function` to the values `in` eight at a time and
// `scalar_function` to each, and counts the lanes that differ.
template <class V, class S>
size_t CountDifferences(const std::vector<uint32_t>& a,
                        const std::vector<uint32_t>& b, V vector_function,
                        S scalar_function) {
  size_t differ = 0;
  for (size_t i = 0; i + 8 <= a.size(); i += 8) {
    alignas(32) uint32_t got[8];
    _mm256_store_si256(
        reinterpret_cast<__m256i*>(got),
        vector_function(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&a[i])),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&b[i]))));
    for (size_t k = 0; k < 8; ++k) {
      differ += got[k] != scalar_function(a[i + k], b[i + k]);
    }
  }
  return differ;
}

// Checks the word arithmetic of the chain against the scalar functions of the
// reference on random words and on the edges of their ranges.
void CheckPrimitives(std::mt19937& g) {
  namespace ref = mf::reference;
  constexpr size_t kCount = 1 << 22;
  std::vector<uint32_t> a(kCount), b(kCount);
  // The bits of a word below 2^24.
  for (uint32_t base = 0; base < (1u << 24); base += kCount) {
    for (size_t i = 0; i < kCount; ++i) a[i] = base + uint32_t(i);
    Check(CountDifferences(
              a, a, [](__m256i x, __m256i) { return mf::intel::BitWidth(x); },
              [](uint32_t x, uint32_t) {
                return uint32_t(std::bit_width(x));
              }) == 0,
          "BitWidth of every word below 2^24");
  }
  // The offsets: u up to 2^21 above zero, and mostly down to -1/2 (a word of
  // 31 bits and more), e of any size that keeps the sum in the word, and the
  // pairs next to the end of the range.
  for (size_t i = 0; i < kCount; ++i) {
    const bool edge = i % 4 == 0;
    const int64_t u =
        edge ? INT32_MIN + int64_t(g() % 64)
             : int64_t(g() % (3u << 21)) - (int64_t{1} << (31 - g() % 20));
    const int64_t e = edge
                          ? -int64_t(g() % 64)
                          : (g() & 1 ? 1 : -1) * int64_t(g() >> (g() % 24 + 5));
    a[i] = uint32_t(int32_t(u));
    b[i] = uint32_t(int32_t(e));
  }
  Check(CountDifferences(
            a, b,
            [](__m256i u, __m256i e) { return mf::intel::Compounded(u, e); },
            [](uint32_t u, uint32_t e) {
              return uint32_t(ref::detail::Compounded(int32_t(u), int32_t(e)));
            }) == 0,
        "Compounded against the reference");
  // The reciprocal and the exponential of a fraction: random words, the ends
  // of the range, and the words with few bits.
  for (size_t i = 0; i < kCount; ++i) {
    switch (i % 4) {
      case 0:
        a[i] = uint32_t(g());
        break;
      case 1:
        a[i] = uint32_t(i % 65536);
        break;
      case 2:
        a[i] = 0u - uint32_t(i % 65536) - 1u;
        break;
      default:
        a[i] = uint32_t(g()) & (0xFFFFFFFFu << (g() % 32));
        break;
    }
    b[i] = 0;
  }
  Check(CountDifferences(
            a, b,
            [](__m256i f, __m256i) {
              return mf::intel::detail::ReciprocalOffset(f);
            },
            [](uint32_t f, uint32_t) {
              return uint32_t(ref::detail::ReciprocalOffset(f));
            }) == 0,
        "ReciprocalOffset against the reference");
  Check(
      CountDifferences(
          a, b,
          [](__m256i f, __m256i) { return mf::intel::detail::Exp2Fraction(f); },
          [](uint32_t f, uint32_t) { return ref::detail::Exp2Fraction(f); }) ==
          0,
      "Exp2Fraction against the reference");
  // The product of two numbers: the mantissa, and the count that adds to the
  // exponents.
  for (size_t i = 0; i < kCount; ++i) {
    a[i] = i % 16 == 0 ? 0u : uint32_t(g()) | 0x80000000u;
    b[i] = i % 16 == 1 ? 0u : uint32_t(g()) | 0x80000000u;
    if (i % 7 == 0) a[i] = 0x80000000u + uint32_t(g() % 4);
    if (i % 11 == 0) b[i] = 0xFFFFFFFFu - uint32_t(g() % 4);
  }
  Check(CountDifferences(
            a, b,
            [](__m256i x, __m256i y) {
              return mf::intel::detail::Multiplied(x, y).mantissa;
            },
            [](uint32_t x, uint32_t y) {
              return uint32_t(
                  ref::detail::Multiplied({uint64_t{x} << 32, -32, false},
                                          {uint64_t{y} << 32, -32, false})
                      .magnitude >>
                  32);
            }) == 0,
        "the mantissa of Multiplied against the reference");
  Check(CountDifferences(
            a, b,
            [](__m256i x, __m256i y) {
              return mf::intel::detail::Multiplied(x, y).count;
            },
            [](uint32_t x, uint32_t y) {
              const ref::detail::Number n =
                  ref::detail::Multiplied({uint64_t{x} << 32, -32, false},
                                          {uint64_t{y} << 32, -32, false});
              return x == 0 || y == 0 ? 31u : uint32_t(n.exponent + 32);
            }) == 0,
        "the exponent count of Multiplied against the reference");
}

// Checks the rounding of the numbers of a block into codes (RoundedCodes)
// against Mf16aCode of the exact integers, for every scale byte and several
// output scales: numbers next to the nodes, to the ties between them (also the
// ties of the nodes two apart above the knee), to the knee, and random ones.
void CheckRounding(std::mt19937& g) {
  namespace d = mf::intel::detail;
  constexpr size_t kCount = 1 << 13;
  const uint32_t targets[] = {0,     1,     2,     3,     99,    5000,  17406,
                              17407, 17408, 17409, 17410, 17411, 20000, 32764,
                              32765, 32766, 32767, 32768, 32769, 40000, 100000};
  alignas(32) uint32_t mantissa[kCount], negative[kCount];
  alignas(32) int32_t exponent[kCount];
  alignas(32) uint32_t got[kCount];
  size_t differ = 0, total = 0;
  for (uint32_t byte = 0; byte < 128; ++byte) {
    const uint32_t mu = 8 + (byte & 7);
    const int x = static_cast<int>(byte >> 3);
    for (const int ko : {-40, -3, 0, 25}) {
      for (size_t i = 0; i < kCount; ++i) {
        uint32_t m = uint32_t(g()) | 0x80000000u;
        int u = 1 + int(g() % 44);
        if (i % 4 != 0) {
          const uint32_t base = targets[g() % std::size(targets)] * mu;
          if (base != 0) {
            u = 32 - std::bit_width(base);
            const int64_t step = int64_t{mu} << u;
            const int64_t deltas[] = {0,
                                      1,
                                      -1,
                                      2,
                                      step / 2,
                                      step / 2 + 1,
                                      step / 2 - 1,
                                      step,
                                      step + 1,
                                      step - 1,
                                      -step,
                                      -step + 1,
                                      -step - 1};
            const int64_t v = (int64_t{base} << u) + deltas[g() % 13];
            if (v >= (int64_t{1} << 31) && v < (int64_t{1} << 32)) {
              m = uint32_t(v);
            }
          }
        }
        mantissa[i] = i % 64 == 0 ? 0 : m;
        exponent[i] = i % 64 == 0 ? d::kZeroExponent : x - 16 + ko - u;
        negative[i] = (g() & 1) != 0 ? 0xFFFFFFFFu : 0u;
      }
      const d::RoundingBlock rounding = d::RoundingOf(byte, ko);
      for (size_t i = 0; i < kCount; i += 8) {
        const d::WordNumbers n = {mf::intel::Load(&mantissa[i]),
                                  mf::intel::Load(&exponent[i]),
                                  mf::intel::Load(&negative[i])};
        _mm256_store_si256(reinterpret_cast<__m256i*>(&got[i]),
                           d::RoundedCodes(n, rounding));
      }
      for (size_t i = 0; i < kCount; ++i) {
        uint32_t want = 0;
        if (mantissa[i] != 0) {
          const mf::i128 magnitude = mf::i128(mantissa[i]) << 32;
          want = mf::Mf16aCode(negative[i] != 0 ? -magnitude : magnitude,
                               (exponent[i] - 32) + 13 - ko, byte);
        }
        differ += got[i] != want;
        ++total;
      }
    }
  }
  std::printf("rounding: %zu numbers, %zu differ\n", total, differ);
  Check(differ == 0, "RoundedCodes against Mf16aCode");
}

// Checks the scale byte of the largest number of a block (ScaleByteOf, 64-bit
// words) against Mf16aNeed (128-bit) for every exponent that matters, the
// mantissas on both sides of every boundary of a byte, and random ones.
void CheckScaleByte(std::mt19937& g) {
  size_t differ = 0, total = 0;
  const auto compare = [&](uint32_t m, int e, int ko) {
    const uint32_t want =
        mf::Mf16aNeed(mf::u128{m} << 32, (e - 32) + 13 - ko + 3);
    differ += mf::intel::detail::ScaleByteOf(m, e, ko) != want;
    ++total;
  };
  for (int t = -45; t <= 6; ++t) {
    // t = e + 16 - ko: ko fixed, e chosen.
    const int ko = int(g() % 21) - 10;
    const int e = t - 16 + ko;
    for (int i = 0; i < 4000; ++i) {
      compare(uint32_t(g()) | 0x80000000u, e, ko);
    }
    // The boundaries: C = 15 Kmax 2^x and the multiples of Kmax 2^x, up and
    // down by one, and the extremes of the mantissa.
    for (int x = 0; x <= 16; ++x) {
      for (uint64_t k = 1; k <= 15; ++k) {
        const uint64_t c = k * mf::kMf16Kmax;
        for (const int d : {-2, -1, 0, 1, 2}) {
          // m = C 2^(x - t) with the delta, when it is a 32-bit mantissa.
          const int shift = x - t;
          const mf::i128 m =
              shift >= 0 ? (mf::i128(c) << shift) : (mf::i128(c) >> -shift);
          const mf::i128 v = m + d;
          if (v >= (mf::i128{1} << 31) && v < (mf::i128{1} << 32)) {
            compare(uint32_t(v), e, ko);
          }
        }
      }
    }
    compare(0x80000000u, e, ko);
    compare(0xFFFFFFFFu, e, ko);
  }
  std::printf("scale byte: %zu numbers, %zu differ\n", total, differ);
  Check(differ == 0, "ScaleByteOf against Mf16aNeed");
}

}  // namespace

int main() {
  std::mt19937 g(2026);
  CheckPrimitives(g);
  CheckRounding(g);
  CheckScaleByte(g);
  const std::vector<Case> all = {
      {"N(0, 1)", Normal(1), Normal(1)},
      {"N(0, 3)", Normal(3), Normal(3)},
      {"N(0, 0.01)", Normal(0.01), Normal(1)},
      {"N(0, 1e-4)", Normal(1e-4), Normal(1e-4)},
      {"U(-8, 8)", Uniform(-8, 8), Normal(1)},
      {"U(-30, 30)", Uniform(-30, 30), Uniform(-30, 30)},
      {"Student t2", HeavyTail(1), HeavyTail(1)},
      {"outliers", Outliers(0.1, 12), Normal(1)},
      {"up outliers", Normal(1), Outliers(0.1, 12)},
      {"block scales", BlockScales(-3, 1), BlockScales(-3, 1)},
      {"wide block scales", BlockScales(-6, 6), BlockScales(-6, 6)},
      {"integers", Integers(20), Integers(20)},
      {"zeros", WithZeros(0.3), WithZeros(0.3)},
      // The largest result belongs to a gate that is not the largest, or whose
      // sigmoid is next to 1/2 (the search for the output scale prunes by the
      // size of gate up).
      {"small gate, outlier up", Normal(0.05), Outliers(1, 1e6)},
      {"tiny gate, outlier up", Normal(1e-5), Outliers(1, 1e6)},
      {"outlier gate, outlier up", Outliers(0.5, 40), Outliers(0.5, 40)},
      {"gate far below zero", Uniform(-3e5, -2e4), Normal(1)},
      {"gate far above zero", Uniform(2e4, 3e5), Normal(1)},
      {"N(0, 3e4)", Normal(3e4), Normal(1)},
      {"N(0, 3e5)", Normal(3e5), Normal(3e5)},
      {"N(0, 1e7)", Normal(1e7), Normal(1)},
      {"N(0, 1e12)", Normal(1e12), Normal(1e12)},
      {"U(-3, 3) large and small", BlockScales(-1, 9), Normal(1)},
      {"N(0, 1e-12)", Normal(1e-12), Normal(1)},
      {"constant", Repeat(2.5f), Repeat(-1.25f)},
      {"all zero", Repeat(0), Repeat(1)},
  };
  for (const Case& c : all) {
    Run(c, 64, 256, g);
    Run(c, 5, 96, g);
    Run(c, 3, 32, g);
  }
  std::printf("SwiGLU AVX2: %zu checks, %s (%zu failures)\n", cases,
              fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
