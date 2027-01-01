// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// SwiGLU and SiLU on the device (kernels/cuda/ops/swiglu.cuh) against the
// reference of the host (kernels/reference/sigmoid.hpp): the codes and the
// scale bytes of the output must be the same bits, for MF16-A and MF8-A inputs
// in every combination, on distributions of every kind, at the output scale
// that the reference chooses and at others (a scale that clips, one that
// flushes). Run on one device: CUDA_VISIBLE_DEVICES=<id>.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "kernels/cuda/ops/swiglu.cuh"
#include "kernels/reference/sigmoid.hpp"
#include "mf/encode.hpp"

namespace ref = mf::reference;
namespace dev = mf::cuda::kernels;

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

// Normal values with a share `zeros` of zeros.
Draw WithZeros(double zeros) {
  return [=](std::mt19937& g, size_t count) {
    std::normal_distribution<double> normal(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<float> v(count);
    for (float& x : v) x = u(g) < zeros ? 0.0f : float(normal(g));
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

struct Case {
  const char* name;
  Draw draw;
};

// A tensor on the host and in device memory.
struct Tensor {
  std::vector<uint8_t> bytes;
  mf::ActView view;
  uint8_t* device = nullptr;
  Tensor(const std::vector<float>& values, size_t rows, size_t cols, int width)
      : bytes(width == 16 ? mf::EncodeMf16a(values.data(), rows, cols)
                          : mf::EncodeMf8a(values.data(), rows, cols)),
        view(mf::ParseAct(bytes.data(), bytes.size())) {
    MF_CUDA_CHECK(cudaMalloc(&device, bytes.size()));
    MF_CUDA_CHECK(
        cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
  }
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&&) = delete;
  Tensor& operator=(Tensor&&) = delete;
  ~Tensor() { cudaFree(device); }
  // Returns the operand of the kernels.
  [[nodiscard]] dev::Operand Operand() const {
    return dev::Operand{device + (view.codes - bytes.data()),
                        device + (view.scale - bytes.data()),
                        dev::ActStrides{view.stride, view.sstride},
                        view.kx - ref::Fraction(view.w)};
  }
};

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0, elements = 0;

// Runs the kernel and the reference on gate (and up) at the output scale `ko`
// and compares the bytes of the codes and of the scale bytes.
void Compare(const std::string& name, const Tensor& gate, const Tensor* up,
             int ko, size_t rows, size_t cols) {
  const size_t code_count = rows * mf::Mf16aYstride(cols);
  const size_t scale_count = rows * mf::Mf16aSstride(cols);
  std::vector<uint16_t> want_codes(code_count, 0), got_codes(code_count, 1);
  std::vector<uint8_t> want_scales(scale_count, 0), got_scales(scale_count, 1);
  mf::Out out;
  out.code = want_codes.data();
  out.scale = want_scales.data();
  out.ystride = mf::Mf16aYstride(cols);
  out.sstride = mf::Mf16aSstride(cols);
  if (up != nullptr) {
    ref::SwiGlu(gate.view, up->view, ko, out);
  } else {
    ref::Silu(gate.view, ko, out);
  }
  uint8_t *device_codes = nullptr, *device_scales = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&device_codes, code_count * 2));
  MF_CUDA_CHECK(cudaMalloc(&device_scales, scale_count));
  MF_CUDA_CHECK(cudaMemset(device_codes, 1, code_count * 2));
  MF_CUDA_CHECK(cudaMemset(device_scales, 1, scale_count));
  const dim3 blocks = dev::ElementwiseGrid(rows, cols);
  const dev::ActStrides strides{mf::Mf16aYstride(cols) * 2,
                                mf::Mf16aSstride(cols)};
  const dev::Operand none{};
  const dev::Operand g = gate.Operand();
  const dev::Operand u = up != nullptr ? up->Operand() : none;
  const int gate_bits = gate.view.w, up_bits = up != nullptr ? up->view.w : 0;
#define MF_LAUNCH_(G_, U_)                                                    \
  if (gate_bits == (G_) && up_bits == (U_)) {                                 \
    dev::SwiGlu<G_, U_><<<blocks, dev::kElementwiseThreads>>>(                \
        g, u, rows, cols, ko, device_codes, device_scales, strides, nullptr); \
  }
  MF_LAUNCH_(16, 16)
  MF_LAUNCH_(16, 8)
  MF_LAUNCH_(8, 16)
  MF_LAUNCH_(8, 8)
  MF_LAUNCH_(16, 0)
  MF_LAUNCH_(8, 0)
#undef MF_LAUNCH_
  MF_CUDA_CHECK(cudaGetLastError());
  MF_CUDA_CHECK(cudaMemcpy(got_codes.data(), device_codes, code_count * 2,
                           cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(cudaMemcpy(got_scales.data(), device_scales, scale_count,
                           cudaMemcpyDeviceToHost));
  cudaFree(device_codes);
  cudaFree(device_scales);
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
  if (bad_codes != 0 || bad_scales != 0) {
    ++fails;
    std::printf("FAIL %s ko %d: %zu codes and %zu scale bytes differ",
                name.c_str(), ko, bad_codes, bad_scales);
    if (first != size_t(-1)) {
      std::printf(" (first at %zu: want %04x got %04x)", first,
                  want_codes[first], got_codes[first]);
    }
    std::printf("\n");
  }
}

// Returns the output scale that the reference chooses.
int ChosenScale(const Tensor& gate, const Tensor* up, size_t rows,
                size_t cols) {
  std::vector<uint16_t> codes(rows * mf::Mf16aYstride(cols));
  std::vector<uint8_t> scales(rows * mf::Mf16aSstride(cols));
  mf::Out out;
  out.code = codes.data();
  out.scale = scales.data();
  out.ystride = mf::Mf16aYstride(cols);
  out.sstride = mf::Mf16aSstride(cols);
  int ko = 0;
  if (up != nullptr) {
    ref::SwiGlu(gate.view, up->view, ref::kAutoOutputScale, out, &ko);
  } else {
    ref::Silu(gate.view, ref::kAutoOutputScale, out, &ko);
  }
  return ko;
}

// The value of RoundingCase::byte that stands for the byte of the number.
constexpr uint32_t kOwnByte = 255;

// A number m 2^e (m with the top bit set), the output scale 2^ko and a scale
// byte to round the number under.
struct RoundingCase {
  uint32_t m;
  int e;
  int ko;
  uint32_t byte;
  bool negative;
};

// Compares the scale byte and the code of the 32-bit rounding
// (math/round.cuh) with those of the general routines of formats/mf16a.cuh on
// the same magnitude m 2^32 at the exponent e - 32 + 13 - ko; counts the
// differences in bad[0] (bytes) and bad[1] (codes), the lowest index of a
// difference in first[0] and first[1].
__global__ void CompareRounding(const RoundingCase* samples, size_t count,
                                unsigned long long* bad,
                                unsigned long long* first) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const RoundingCase c = samples[i];
  const dev::Num n{c.m, c.e, c.negative};
  const dev::U128 magnitude{0, c.m, 0, 0};
  const int exponent = c.e - 32 + 13 - c.ko;
  const uint32_t want_byte = dev::ScaleByteNeeded(magnitude, exponent + 3);
  const uint32_t got_byte = dev::ScaleByteOfKey(dev::ExponentKey(n), n.m, c.ko);
  if (want_byte != got_byte) {
    atomicAdd(&bad[0], 1ull);
    atomicMin(&first[0], static_cast<unsigned long long>(i));
  }
  const uint32_t byte = c.byte == kOwnByte ? want_byte : c.byte;
  const uint32_t want_code = dev::RoundMf16A(
      dev::SignedProduct{magnitude, c.negative}, exponent, byte);
  const uint32_t got_code =
      dev::CodeOfNum(n, c.e + 16 - c.ko, dev::RoundingOfByte(byte));
  if (want_code != got_code) {
    atomicAdd(&bad[1], 1ull);
    atomicMin(&first[1], static_cast<unsigned long long>(i));
  }
  // The one-division rounding of a block with a byte below 127, for a number
  // under its own byte (where no number of the block is above the byte).
  if (c.byte == kOwnByte && want_byte != 127) {
    const uint32_t node = dev::FastNode(
        c.m, static_cast<int>(want_byte >> 3) + c.ko - 17 - c.e,
        8 + (want_byte & 7), dev::kInverseOfMu[want_byte & 7] << 7);
    const uint32_t fast_code =
        node == 0 ? 0u : (node | (c.negative ? 0x8000u : 0u));
    if (want_code != fast_code) {
      atomicAdd(&bad[2], 1ull);
      atomicMin(&first[2], static_cast<unsigned long long>(i));
    }
  }
}

// Returns the numbers of random sizes and exponents, and the numbers that lie
// on the boundaries of the scale bytes and next to them.
std::vector<RoundingCase> RoundingCases(std::mt19937_64& g, size_t count) {
  std::vector<RoundingCase> samples;
  samples.reserve(count);
  const auto random_byte = [&] { return uint32_t(g() % 128); };
  while (samples.size() < count) {
    RoundingCase c{};
    c.m = 0x80000000u | uint32_t(g());
    c.negative = (g() & 1) != 0;
    c.ko = int(g() % 201) - 100;
    const int kind = int(g() % 4);
    if (kind == 0) {  // Anywhere.
      c.e = int(g() % 401) - 200;
    } else if (kind ==
               1) {  // The exponents that matter: V = m 2^t, t = e + 16 - ko.
      c.e = int(g() % 53) - 45 - 16 + c.ko + 3;
    } else if (kind == 2) {  // Half of the mantissas are short.
      c.e = int(g() % 53) - 45 - 16 + c.ko + 3;
      c.m &= 0xFFFFF000u | (uint32_t(g()) & 1 ? 0xFFFFFFFFu : 0);
    } else {  // A boundary of a byte: V = (8 + i) Kmax 2^x, and next to it.
      const uint64_t boundary = uint64_t(8 + g() % 8) * mf::kMf16Kmax
                                << (g() % 16);
      const int length = 64 - __builtin_clzll(boundary);
      // Both are cut below when the boundary is longer than 32 bits.
      // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
      uint64_t m = boundary;
      // NOLINTNEXTLINE(misc-const-correctness)
      int t = length - 32;
      if (length > 32) {
        if ((boundary & ((uint64_t{1} << (length - 32)) - 1)) != 0) continue;
        m = boundary >> (length - 32);
      } else {
        m = boundary << (32 - length);
      }
      c.m = uint32_t(m) + uint32_t(int(g() % 3) - 1);
      if ((c.m & 0x80000000u) == 0) continue;
      c.e = t - 16 + c.ko;
    }
    // Half of the bytes are those of the numbers themselves (kOwnByte), the
    // rest arbitrary, among them bytes too small, which give the cap.
    c.byte = (g() & 1) != 0 ? kOwnByte : random_byte();
    samples.push_back(c);
  }
  return samples;
}

void CheckRoundingRoutines() {
  std::mt19937_64 g(7);
  constexpr size_t kCount = size_t{1} << 23;
  const std::vector<RoundingCase> samples = RoundingCases(g, kCount);
  RoundingCase* device_cases = nullptr;
  unsigned long long *bad = nullptr, *first = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&device_cases, kCount * sizeof(RoundingCase)));
  MF_CUDA_CHECK(cudaMalloc(&bad, 3 * sizeof(unsigned long long)));
  MF_CUDA_CHECK(cudaMalloc(&first, 3 * sizeof(unsigned long long)));
  MF_CUDA_CHECK(cudaMemcpy(device_cases, samples.data(),
                           kCount * sizeof(RoundingCase),
                           cudaMemcpyHostToDevice));
  const unsigned long long zero[3] = {0, 0, 0}, none[3] = {~0ull, ~0ull, ~0ull};
  MF_CUDA_CHECK(cudaMemcpy(bad, zero, sizeof(zero), cudaMemcpyHostToDevice));
  MF_CUDA_CHECK(cudaMemcpy(first, none, sizeof(none), cudaMemcpyHostToDevice));
  CompareRounding<<<unsigned((kCount + 255) / 256), 256>>>(device_cases, kCount,
                                                           bad, first);
  MF_CUDA_CHECK(cudaGetLastError());
  unsigned long long got_bad[3], got_first[3];
  MF_CUDA_CHECK(
      cudaMemcpy(got_bad, bad, sizeof(got_bad), cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(
      cudaMemcpy(got_first, first, sizeof(got_first), cudaMemcpyDeviceToHost));
  cudaFree(device_cases);
  cudaFree(bad);
  cudaFree(first);
  std::printf(
      "rounding in 32-bit words: %zu numbers, %llu scale bytes and "
      "%llu codes differ from the general routines, %llu codes of the "
      "one-division rounding\n",
      kCount, got_bad[0], got_bad[1], got_bad[2]);
  for (int k = 0; k < 3; ++k) {
    if (got_bad[k] != 0) {
      const RoundingCase& c = samples[got_first[k]];
      std::printf("  first %s: m %08x e %d ko %d byte %u\n",
                  k == 0 ? "byte" : (k == 1 ? "code" : "fast code"), c.m, c.e,
                  c.ko, c.byte);
      ++fails;
    }
  }
}

}  // namespace

int main() {
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  std::printf("device: %s\n", properties.name);
  const std::vector<Case> distributions = {
      {"N(0, 1)", Normal(0, 1)},
      {"N(0, 3)", Normal(0, 3)},
      {"N(0, 0.01)", Normal(0, 0.01)},
      {"N(0, 1e-4)", Normal(0, 1e-4)},
      {"N(0, 1e-9)", Normal(0, 1e-9)},
      {"U(-8, 8)", Uniform(-8, 8)},
      {"U(-30, 30)", Uniform(-30, 30)},
      {"U(-20000, 20000)", Uniform(-20000, 20000)},
      {"Student t2", HeavyTail(1)},
      {"Student t2 x 100", HeavyTail(100)},
      {"outliers 0.1 / 12", Outliers(0.1, 12)},
      {"outliers 1 / 5000", Outliers(1, 5000)},
      {"block scales 1e-3 .. 10", BlockScales(-3, 1)},
      {"block scales 1e-9 .. 1e4", BlockScales(-9, 4)},
      {"3% zeros", WithZeros(0.03)},
      {"integers +-20", Integers(20)},
  };
  CheckRoundingRoutines();
  std::mt19937 g(2026);
  // The first shape is run with every distribution; the others, which take
  // more than one block along a row (2080 columns) and more rows than the grid
  // of blocks (700 rows), with the first few.
  struct Shape {
    size_t rows, cols;
    size_t distributions;
  };
  const Shape shapes[] = {
      {192, 1024, distributions.size()}, {700, 96, 6}, {300, 2080, 6}};
  for (const Shape& shape : shapes) {
    const size_t kRows = shape.rows, kCols = shape.cols, kCount = kRows * kCols;
    for (size_t d = 0; d < shape.distributions; ++d) {
      const Case& c = distributions[d];
      for (const int gate_width : {16, 8}) {
        for (const int up_width : {16, 8, 0}) {
          const Tensor gate(c.draw(g, kCount), kRows, kCols, gate_width);
          // The up projection is a second draw of a different kind of values.
          const Draw& other = distributions[g() % distributions.size()].draw;
          const Tensor* up_ptr = nullptr;
          const Tensor up_tensor(other(g, kCount), kRows, kCols,
                                 up_width == 0 ? 16 : up_width);
          if (up_width != 0) up_ptr = &up_tensor;
          const std::string name =
              std::string(up_width == 0 ? "silu " : "swiglu ") + c.name +
              " (gate MF" + std::to_string(gate_width) + "-A" +
              (up_width == 0 ? ")"
                             : ", up MF" + std::to_string(up_width) + "-A)") +
              " " + std::to_string(kRows) + "x" + std::to_string(kCols);
          const int ko = ChosenScale(gate, up_ptr, kRows, kCols);
          // The chosen scale, and scales that clip and that flush.
          for (const int shift : {0, -3, -9, 5, 24}) {
            Compare(name, gate, up_ptr, ko + shift, kRows, kCols);
          }
        }
      }
    }
  }
  std::printf(
      "SwiGLU on the device: %zu cases, %zu elements, %s (%zu failures)\n",
      cases, elements, fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
