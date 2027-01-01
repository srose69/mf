// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The device codec and the product on MF-A tensors in device memory
// (mf/cuda/codec.hpp) against the host: the encoders (float32, float16,
// bfloat16 to MF8-A and MF16-A, the automatic and a given exponent) byte for
// byte against EncodeMf8a / EncodeMf16a, the casts of activations and weights
// against DecodeActs / DecodeBsmf, the row sums, and the product (and a chain
// of two products: the output of a layer as the input of the next) against the
// scalar reference. Run on one device: CUDA_VISIBLE_DEVICES=<id>.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <random>
#include <vector>

#include "kernels/reference/gemm.hpp"
#include "kernels/reference/mfw.hpp"
#include "kernels/reference/ops.hpp"
#include "mf/cuda.hpp"
#include "mf/cuda/codec.hpp"
#include "mf/encode.hpp"
#include "support/random.hpp"

using namespace mf;

namespace {

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0;

void Check(bool ok, const char* what, const char* detail = "") {
  ++cases;
  if (!ok && ++fails <= 20) std::printf("FAIL %s %s\n", what, detail);
}

// The 16 bits of a __half or __nv_bfloat16.
template <class T>
uint16_t Bits16Of(const T& h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

template <class T>
struct Device {
  T* p = nullptr;
  size_t count = 0;
  explicit Device(size_t n) : count(n) {
    MF_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 1)));
  }
  Device(const T* host, size_t n) : Device(n) {
    MF_CUDA_CHECK(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&&) = delete;
  Device& operator=(Device&&) = delete;
  [[nodiscard]] std::vector<T> Download() const {
    std::vector<T> v(count);
    MF_CUDA_CHECK(
        cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

// The values of the three element types as the bits of the device buffer and as
// exact doubles for the host encoders.
struct Values {
  cuda::Dtype type;
  std::vector<uint32_t> bits32;
  std::vector<uint16_t> bits16;
  std::vector<double> exact;
};

Values MakeValues(cuda::Dtype type, const std::vector<float>& raw) {
  Values v{type, {}, {}, {}};
  for (float f : raw) {
    float back = f;
    if (type == cuda::Dtype::kF32) {
      uint32_t b;
      std::memcpy(&b, &f, 4);
      v.bits32.push_back(b);
    } else if (type == cuda::Dtype::kF16) {
      __half h = __float2half_rn(f);
      back = __half2float(h);
      if (!std::isfinite(back)) {
        h = __float2half_rn(0.0f);
        back = 0.0f;
      }
      v.bits16.push_back(Bits16Of(h));
    } else {
      __nv_bfloat16 h = __float2bfloat16_rn(f);
      back = __bfloat162float(h);
      if (!std::isfinite(back)) {
        h = __float2bfloat16_rn(0.0f);
        back = 0.0f;
      }
      v.bits16.push_back(Bits16Of(h));
    }
    v.exact.push_back(double(back));
  }
  return v;
}

// Random values of a kind: Gaussian, outlier channels, Laplace under row
// scales, blocks of zeros, tiny and huge magnitudes, powers of two.
std::vector<float> RandomValues(std::mt19937& g, size_t rows, size_t cols,
                                int kind) {
  std::normal_distribution<float> normal(0, 1);
  std::vector<float> v(rows * cols);
  for (size_t r = 0; r < rows; ++r) {
    const float row_scale = std::ldexp(1.0f, int(g() % 9) - 4);
    for (size_t c = 0; c < cols; ++c) {
      float x = normal(g);
      switch (kind) {
        case 1:
          x *= (c % 61 == 7) ? 90.0f : 1.0f;
          break;
        case 2:
          x = std::copysign(
                  std::log(1.0f - static_cast<float>(g() % 1000) / 1001.0f),
                  normal(g)) *
              row_scale;
          break;
        case 3:
          x = ((c / 32 + r) % 3 == 0) ? 0.0f : x;
          break;
        case 4:
          x *= 1e-6f;
          break;
        case 5:
          x *= 3e4f;
          break;
        case 6:
          x = std::copysign(std::ldexp(1.0f, int(g() % 20) - 10), x);
          break;
        default:
          break;
      }
      v[r * cols + c] = x;
    }
  }
  return v;
}

const void* BitsOf(const Values& v, Device<uint32_t>& d32,
                   Device<uint16_t>& d16) {
  return v.type == cuda::Dtype::kF32 ? static_cast<const void*>(d32.p)
                                     : static_cast<const void*>(d16.p);
}

// The bytes of the host encoder for the exact values: the tensor with its
// header.
std::vector<uint8_t> HostEncode(const Values& v, size_t rows, size_t cols,
                                int width, bool automatic, int kx) {
  if (width == 8)
    return automatic ? EncodeMf8a(v.exact.data(), rows, cols)
                     : EncodeMf8a(v.exact.data(), rows, cols, kx);
  return automatic ? EncodeMf16a(v.exact.data(), rows, cols)
                   : EncodeMf16a(v.exact.data(), rows, cols, kx);
}

// Allocates the device buffers of an MF-A tensor, zeroed.
struct DeviceActs {
  Device<uint8_t> codes, scales;
  cuda::ActRef ref;
  DeviceActs(size_t rows, size_t cols, int width, int kx)
      : codes(rows * cuda::ActCodeStride(cols, width)),
        scales(rows * cuda::ActScaleStride(cols)) {
    MF_CUDA_CHECK(cudaMemset(codes.p, 0, codes.count));
    MF_CUDA_CHECK(cudaMemset(scales.p, 0, scales.count));
    ref = cuda::ActRef{codes.p, scales.p, rows, cols, width, kx};
  }
  DeviceActs(const ActView& x)
      : codes(x.codes, x.rows * x.stride), scales(x.scale, x.rows * x.sstride) {
    ref = cuda::ActRef{codes.p, scales.p, x.rows, x.cols, x.w, x.kx};
  }
};

// Compares the device tensor with the host bytes: the codes and the scale bytes
// of every row.
bool SameActs(const DeviceActs& d, const std::vector<uint8_t>& host) {
  const ActView h = ParseAct(host.data(), host.size());
  const std::vector<uint8_t> codes = d.codes.Download(),
                             scales = d.scales.Download();
  const size_t used = h.cols * size_t(h.w / 8);
  for (size_t r = 0; r < h.rows; ++r) {
    if (std::memcmp(codes.data() + r * h.stride, h.codes + r * h.stride,
                    used) != 0)
      return false;
    if (std::memcmp(scales.data() + r * h.sstride, h.scale + r * h.sstride,
                    h.cols / 32) != 0)
      return false;
  }
  return true;
}

void TestEncoders(std::mt19937& g) {
  const size_t shapes[][2] = {
      {1, 32}, {3, 64}, {17, 288}, {64, 1056}, {5, 4096}};
  for (const auto type :
       {cuda::Dtype::kF32, cuda::Dtype::kF16, cuda::Dtype::kBf16}) {
    for (const auto& shape : shapes) {
      const size_t rows = shape[0], cols = shape[1];
      for (int kind = 0; kind < 7; ++kind) {
        const Values v = MakeValues(type, RandomValues(g, rows, cols, kind));
        Device<uint32_t> d32(v.bits32.data(), v.bits32.size());
        Device<uint16_t> d16(v.bits16.data(), v.bits16.size());
        const void* x = BitsOf(v, d32, d16);
        for (const int width : {8, 16}) {
          char what[128];
          (void)std::snprintf(what, sizeof(what),
                              "encoder type %d MF%d-A %zux%zu kind %d",
                              int(type), width, rows, cols, kind);
          const std::vector<uint8_t> automatic =
              HostEncode(v, rows, cols, width, true, 0);
          const int kx =
              ActView(ParseAct(automatic.data(), automatic.size())).kx;
          Check(cuda::FindExponent(x, type, rows, cols, width, nullptr) == kx,
                what, "(find_exponent)");
          for (const int shift : {0, -3, 5}) {
            const int use = kx + shift;
            const DeviceActs y(rows, cols, width, use);
            cuda::CastToActs(x, type, y.ref, nullptr);
            MF_CUDA_CHECK(cudaDeviceSynchronize());
            Check(SameActs(y, HostEncode(v, rows, cols, width, false, use)),
                  what, "(bytes)");
          }
        }
      }
    }
  }
}

// float32, float16 or bfloat16 bits of a float, for the comparison of the
// casts.
uint32_t ElementBits(cuda::Dtype type, float f) {
  if (type == cuda::Dtype::kF32) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
  }
  if (type == cuda::Dtype::kF16) return Bits16Of(__float2half_rn(f));
  return Bits16Of(__float2bfloat16_rn(f));
}

// The cast of a device buffer of `type` back to the bits the host expects.
std::vector<uint32_t> DownloadBits(cuda::Dtype type, const void* p, size_t n) {
  std::vector<uint32_t> out(n);
  if (type == cuda::Dtype::kF32) {
    std::vector<uint32_t> v(n);
    MF_CUDA_CHECK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return v;
  }
  std::vector<uint16_t> v(n);
  MF_CUDA_CHECK(cudaMemcpy(v.data(), p, n * 2, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) out[i] = v[i];
  return out;
}

void TestActsCasts(std::mt19937& g) {
  for (const int width : {8, 16}) {
    for (const size_t cols : {32u, 96u, 1056u}) {
      const size_t rows = 7;
      const std::vector<uint8_t> bytes =
          RandomAct(g, rows, cols, int(g() % 9) - 4, false, width);
      const ActView h = ParseAct(bytes.data(), bytes.size());
      const DeviceActs d(h);
      std::vector<float> want(rows * cols);
      DecodeActs(h, want.data());
      for (const auto type :
           {cuda::Dtype::kF32, cuda::Dtype::kF16, cuda::Dtype::kBf16}) {
        const size_t elem = type == cuda::Dtype::kF32 ? 4 : 2;
        const Device<uint8_t> out(rows * cols * elem);
        cuda::CastActs(d.ref, type, out.p, nullptr);
        MF_CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<uint32_t> got =
            DownloadBits(type, out.p, rows * cols);
        bool ok = true;
        for (size_t i = 0; i < want.size(); ++i)
          ok &= got[i] == ElementBits(type, want[i]);
        Check(ok, "cast_acts", "");
      }
      Check(cuda::ActivationL1(d.ref, nullptr) == ActivationL1(h),
            "activation_l1", "");
    }
  }
}

void TestWeightCasts(std::mt19937& g) {
  for (const int w : {4, 6, 8}) {
    for (const int b : {8, 16, 32}) {
      for (const bool q : {false, true}) {
        const size_t rows = 70, cols = 96;
        const std::vector<uint8_t> steps = RandomSteps(g, w, false);
        const std::vector<uint8_t> bytes =
            RandomTensor(g, rows, cols, w, b, false, Layout::kLane,
                         q ? steps.data() : nullptr);
        const BsmfView v = ParseBsmf(bytes.data(), bytes.size());
        std::vector<float> want(rows * cols);
        DecodeBsmf(v, want.data());
        const cuda::DeviceWeights dw(v);
        for (const auto type : {cuda::Dtype::kF32, cuda::Dtype::kBf16}) {
          const size_t elem = type == cuda::Dtype::kF32 ? 4 : 2;
          const Device<uint8_t> out(rows * cols * elem);
          cuda::CastWeights(dw, type, out.p, nullptr);
          MF_CUDA_CHECK(cudaDeviceSynchronize());
          const std::vector<uint32_t> got =
              DownloadBits(type, out.p, rows * cols);
          bool ok = true;
          for (size_t i = 0; i < want.size(); ++i)
            ok &= got[i] == ElementBits(type, want[i]);
          char what[64];
          (void)std::snprintf(what, sizeof(what),
                              "cast_weights BSMF%d b%d q=%d", w, b, int(q));
          Check(ok, what);
        }
      }
    }
  }
}

// Returns the bytes of the MF16-A tensor (header, codes, scale bytes) of a
// product result `r`: tokens x outputs values, the exponent ko.
std::vector<uint8_t> ActBytes(const Mf16aResult& r) {
  const size_t cs = cuda::ActCodeStride(r.M, 16),
               ss = cuda::ActScaleStride(r.M);
  std::vector<uint8_t> bytes(16 + (cs + ss) * r.N, 0);
  std::memcpy(bytes.data() + 16, r.codes.data(), cs * r.N);
  std::memcpy(bytes.data() + 16 + cs * r.N, r.scales.data(), ss * r.N);
  const std::array<uint8_t, 16> head{'M', 'F', 'A', 'C', 16, 1};
  std::memcpy(bytes.data(), head.data(), 6);
  const int16_t kx = int16_t(r.ko);
  const uint32_t rows = uint32_t(r.N), cols = uint32_t(r.M);
  std::memcpy(bytes.data() + 6, &kx, 2);
  std::memcpy(bytes.data() + 8, &rows, 4);
  std::memcpy(bytes.data() + 12, &cols, 4);
  return bytes;
}

// The scalar reference product into MF16-A: the codes and the scale bytes of
// the output of x W^T.
std::vector<uint8_t> ReferenceLinear(const BsmfView& w, const ActView& x,
                                     int ko) {
  Mf16aResult r(w.rows, x.rows, ko);
  const Out o = r.MakeOut(w.t, x.Exponent());
  reference::Gemm(w, x, o);
  return ActBytes(r);
}

// The same for MF weights without blocks.
std::vector<uint8_t> ReferenceLinear(const MfwView& w, const ActView& x,
                                     int ko) {
  Mf16aResult r(w.rows, x.rows, ko);
  Out o;
  o.code = r.codes.data();
  o.scale = r.scales.data();
  o.ystride = r.Ystride();
  o.sstride = r.Sstride();
  o.mt = 1;
  o.E = MfwScales(w.exponent, x.Exponent(), ko);
  reference::GemmMfw(w, x, o);
  return ActBytes(r);
}

template <class Enqueue>
void Replay(cudaStream_t stream, Enqueue enqueue, bool trim = false) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  MF_CUDA_CHECK(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  enqueue();
  MF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  MF_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
  if (trim) cuda::TrimWorkspace();
  MF_CUDA_CHECK(cudaGraphLaunch(executable, stream));
  MF_CUDA_CHECK(cudaGraphLaunch(executable, stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  MF_CUDA_CHECK(cudaGraphExecDestroy(executable));
  MF_CUDA_CHECK(cudaGraphDestroy(graph));
}

void TestSharedPlanes(std::mt19937& g, int device, int width, size_t N) {
  constexpr size_t M = 64, K = 128;
  constexpr int ko = -12;
  const auto wb = RandomTensor(g, M, K, 4, 16, false, Layout::kLane);
  const auto xb = RandomAct(g, N, K, -4, false, width);
  const BsmfView wv = ParseBsmf(wb.data(), wb.size());
  const ActView xv = ParseAct(xb.data(), xb.size());
  const auto expected = ReferenceLinear(wv, xv, ko);
  const cuda::DeviceWeights w(wv);
  const cuda::DeviceActs x(xv);
  Check(!x.HasPlanes(), "owned DeviceActs starts without planes");
  cuda::DeviceResult a(w, x, Output::kMf16a), b(w, x, Output::kMf16a);
  cuda::Options sa, sb;
  MF_CUDA_CHECK(cudaStreamCreateWithFlags(&sa.stream, cudaStreamNonBlocking));
  MF_CUDA_CHECK(cudaStreamCreateWithFlags(&sb.stream, cudaStreamNonBlocking));
  cudaGraph_t cold = nullptr;
  MF_CUDA_CHECK(
      cudaStreamBeginCapture(sa.stream, cudaStreamCaptureModeThreadLocal));
  {
    bool rejected = false;
    try {
      cuda::Gemm(w, x, ko, a, sa);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Check(rejected, "cold planes are rejected before CUDA graph allocation");
  }
  MF_CUDA_CHECK(cudaStreamEndCapture(sa.stream, &cold));
  MF_CUDA_CHECK(cudaGraphDestroy(cold));
  Check(!x.HasPlanes(), "rejected capture does not publish planes");

  std::promise<void> start;
  const auto ready = start.get_future().share();
  auto run = [&](cuda::DeviceResult& y, const cuda::Options& opt) {
    MF_CUDA_CHECK(cudaSetDevice(device));
    ready.wait();
    cuda::Gemm(w, x, ko, y, opt);
    MF_CUDA_CHECK(cudaStreamSynchronize(opt.stream));
  };
  auto first = std::async(std::launch::async, [&] { run(a, sa); });
  auto second = std::async(std::launch::async, [&] { run(b, sb); });
  start.set_value();
  first.get();
  second.get();
  Check(x.HasPlanes() && ActBytes(cuda::DownloadMf16a(a)) == expected &&
            ActBytes(cuda::DownloadMf16a(b)) == expected,
        "shared const DeviceActs across two nonblocking streams");
  Replay(sb.stream, [&] { cuda::Gemm(w, x, ko, b, sb); });
  Check(ActBytes(cuda::DownloadMf16a(b)) == expected,
        "warmed DeviceActs GEMV graph replays exactly");
  MF_CUDA_CHECK(cudaStreamDestroy(sa.stream));
  MF_CUDA_CHECK(cudaStreamDestroy(sb.stream));
}

void TestGraphLinear(std::mt19937& g, int width, size_t N) {
  constexpr size_t M = 64, K = 128;
  constexpr int ko = -12;
  const auto steps = RandomSteps(g, 4, false);
  const auto ub = RandomTensor(g, M, K, 4, 16, false, Layout::kLane);
  const auto qb =
      RandomTensor(g, M, K, 4, 16, false, Layout::kLane, steps.data());
  const auto mb = RandomMfw(g, M, K, 8, -7, Layout::kLane);
  const auto xb = RandomAct(g, N, K, -4, false, width);
  const auto uv = ParseBsmf(ub.data(), ub.size());
  const auto qv = ParseBsmf(qb.data(), qb.size());
  const auto mv = ParseMfw(mb.data(), mb.size());
  const auto xv = ParseAct(xb.data(), xb.size());
  const cuda::DeviceWeights u(uv), q(qv);
  const cuda::DeviceMfw m(mv);
  const DeviceActs x(xv), y(N, M, 16, 0);
  cuda::ActRef yref = y.ref;
  const size_t bytes = cuda::LinearWorkspaceBytes(u, x.ref);
  const Device<int8_t> scratch(bytes);
  const size_t plane_bytes = (width == 16 ? 3 : 2) * N * K;
  Check(bytes == (N == 32 ? 0 : plane_bytes) &&
            cuda::LinearWorkspaceBytes(m, x.ref) == plane_bytes &&
            cuda::LinearWorkspaceBytes(q, x.ref) == 0,
        "workspace sizing for U, Q and MFW");
  cudaStream_t stream = nullptr;
  MF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  // Warmup cannot make a cached pointer safe for a graph: TrimWorkspace may
  // release it later. Graphs use caller-owned planes instead.
  cuda::Linear(u, x.ref, yref, ko, stream);
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (bytes != 0) {
    bool rejected = false;
    try {
      cuda::Linear(u, x.ref, yref, ko, {scratch.p, bytes - 1}, stream);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Check(rejected, "Linear refuses insufficient caller workspace");
    rejected = false;
    try {
      cuda::Linear(u, x.ref, yref, ko, {scratch.p + 1, bytes}, stream);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Check(rejected, "Linear refuses unaligned caller workspace");
  }
  Replay(stream, [&] {
    if (bytes != 0) {
      bool rejected = false;
      try {
        cuda::Linear(u, x.ref, yref, ko, stream);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      Check(rejected, "warmed Linear cache is refused during capture");
    }
    cuda::Linear(u, x.ref, yref, ko, {scratch.p, bytes}, stream);
  });
  Check(SameActs(y, ReferenceLinear(uv, xv, ko)), "Linear GEMV graph output");
  Replay(
      stream,
      [&] { cuda::Linear(u, x.ref, yref, ko, {scratch.p, bytes}, stream); },
      true);
  Check(SameActs(y, ReferenceLinear(uv, xv, ko)),
        "caller workspace remains usable after trimming the cache");
  Replay(stream, [&] { cuda::Linear(q, x.ref, yref, ko, stream); });
  Check(SameActs(y, ReferenceLinear(qv, xv, ko)),
        "Linear profile Q graph output");
  const Device<int8_t> mfw_scratch(plane_bytes);
  Replay(stream, [&] {
    cuda::LinearMfw(m, x.ref, yref, ko, {mfw_scratch.p, plane_bytes}, stream);
  });
  Check(SameActs(y, ReferenceLinear(mv, xv, ko)), "LinearMfw graph output");
  MF_CUDA_CHECK(cudaStreamDestroy(stream));
}

void TestLinear(std::mt19937& g) {
  for (const int w : {4, 6, 8}) {
    for (const int b : {8, 16, 32}) {
      for (const bool q : {false, true}) {
        for (const int width : {8, 16}) {
          const size_t M = 96, K = 160, N = 5;
          const std::vector<uint8_t> steps = RandomSteps(g, w, false);
          const std::vector<uint8_t> wb = RandomTensor(
              g, M, K, w, b, false, Layout::kLane, q ? steps.data() : nullptr);
          const BsmfView wv = ParseBsmf(wb.data(), wb.size());
          const std::vector<uint8_t> xb =
              RandomAct(g, N, K, int(g() % 5) - 2, false, width);
          const ActView xv = ParseAct(xb.data(), xb.size());
          const cuda::DeviceWeights dw(wv);
          const DeviceActs x(xv);
          const int ko = int(g() % 7) - 3;
          // the layer: y = x W^T, MF16-A, the scale ko
          const DeviceActs y(N, M, 16, 0);
          cuda::ActRef yref = y.ref;
          cuda::Linear(dw, x.ref, yref, ko, nullptr);
          MF_CUDA_CHECK(cudaDeviceSynchronize());
          char what[96];
          (void)std::snprintf(what, sizeof(what),
                              "linear BSMF%d b%d q=%d MF%d-A", w, b, int(q),
                              width);
          const std::vector<uint8_t> want = ReferenceLinear(wv, xv, ko);
          Check(yref.kx == ko && SameActs(y, want), what);
          // The tile loads the codes by vectors: a buffer off a 16-byte
          // boundary is refused.
          const Device<uint8_t> unaligned(x.codes.count + 1);
          MF_CUDA_CHECK(cudaMemcpy(unaligned.p + 1, x.codes.p, x.codes.count,
                                   cudaMemcpyDeviceToDevice));
          cuda::ActRef xref = x.ref;
          xref.codes = unaligned.p + 1;
          bool refused = false;
          try {
            cuda::Linear(dw, xref, yref, ko, nullptr);
          } catch (const std::invalid_argument&) {
            refused = true;
          }
          Check(refused, "linear: unaligned packed codes are refused");
          // the chain: y is the activation of the next layer, as it is
          const std::vector<uint8_t> w2b =
              RandomTensor(g, 64, M, w, b, false, Layout::kLane);
          const BsmfView w2 = ParseBsmf(w2b.data(), w2b.size());
          const cuda::DeviceWeights dw2(w2);
          const DeviceActs z(N, 64, 16, 0);
          cuda::ActRef zref = z.ref;
          cuda::Linear(dw2, yref, zref, ko - 1, nullptr);
          MF_CUDA_CHECK(cudaDeviceSynchronize());
          const std::vector<uint8_t>& hy = want;
          const ActView hyv = ParseAct(hy.data(), hy.size());
          (void)std::snprintf(what, sizeof(what),
                              "linear chain BSMF%d b%d q=%d MF%d-A", w, b,
                              int(q), width);
          Check(SameActs(z, ReferenceLinear(w2, hyv, ko - 1)), what);
        }
      }
    }
  }
}

// The product of MF weights without blocks on MF-A tensors in device memory
// against the scalar reference, and a chain of two products.
void TestLinearMfw(std::mt19937& g) {
  for (const int w : {4, 6, 8, 16}) {
    for (const bool q : {false, true}) {
      for (const int width : {8, 16}) {
        const size_t M = 96, K = 160, N = 5;
        const std::vector<int32_t> steps = RandomMfwSteps(g, w, false);
        const std::vector<uint8_t> wb =
            RandomMfw(g, M, K, w, int(g() % 9) - 4, Layout::kLane,
                      q ? steps.data() : nullptr);
        const MfwView wv = ParseMfw(wb.data(), wb.size());
        const std::vector<uint8_t> xb =
            RandomAct(g, N, K, int(g() % 5) - 2, false, width);
        const ActView xv = ParseAct(xb.data(), xb.size());
        const cuda::DeviceMfw dw(wv);
        const DeviceActs x(xv);
        const int ko = int(g() % 7) - 3;
        const DeviceActs y(N, M, 16, 0);
        cuda::ActRef yref = y.ref;
        cuda::LinearMfw(dw, x.ref, yref, ko, nullptr);
        MF_CUDA_CHECK(cudaDeviceSynchronize());
        char what[96];
        (void)std::snprintf(what, sizeof(what), "linear MF%d q=%d MF%d-A", w,
                            int(q), width);
        const std::vector<uint8_t> want = ReferenceLinear(wv, xv, ko);
        Check(yref.kx == ko && SameActs(y, want), what);
        // the chain: y is the activation of the next layer, as it is
        const std::vector<uint8_t> w2b =
            RandomMfw(g, 64, M, w, 0, Layout::kLane);
        const MfwView w2 = ParseMfw(w2b.data(), w2b.size());
        const cuda::DeviceMfw dw2(w2);
        const DeviceActs z(N, 64, 16, 0);
        cuda::ActRef zref = z.ref;
        cuda::LinearMfw(dw2, yref, zref, ko - 1, nullptr);
        MF_CUDA_CHECK(cudaDeviceSynchronize());
        const ActView hyv = ParseAct(want.data(), want.size());
        (void)std::snprintf(what, sizeof(what), "linear chain MF%d q=%d MF%d-A",
                            w, int(q), width);
        Check(SameActs(z, ReferenceLinear(w2, hyv, ko - 1)), what);
      }
    }
  }
}

// The sum and the product on the device against the scalar reference
// (kernels/reference/ops.hpp), operands of both widths, any output scale (the
// saturating ones too).
void TestOps(std::mt19937& g) {
  for (const int wa : {8, 16}) {
    for (const int wb : {8, 16}) {
      for (int rep = 0; rep < 30; ++rep) {
        const size_t rows = 1 + g() % 6, cols = 32 * (1 + g() % 5);
        const std::vector<uint8_t> da =
            RandomAct(g, rows, cols, int(g() % 9) - 4, rep % 5 == 0, wa);
        const std::vector<uint8_t> db =
            RandomAct(g, rows, cols, int(g() % 9) - 4, rep % 5 == 0, wb);
        const ActView a = ParseAct(da.data(), da.size()),
                      b = ParseAct(db.data(), db.size());
        const DeviceActs xa(a), xb(b);
        for (const bool multiply : {false, true}) {
          const int base = multiply ? a.kx - reference::Fraction(wa) + b.kx -
                                          reference::Fraction(wb)
                                    : std::min(a.kx - reference::Fraction(wa),
                                               b.kx - reference::Fraction(wb));
          const int ko = base + (multiply ? 40 : 14) + int(g() % 24);
          Mf16aResult want(cols, rows, ko);
          const Out o = want.MakeOut(1.0f, 0);
          if (multiply)
            reference::Mul(a, b, ko, o);
          else
            reference::Add(a, b, ko, o);
          const DeviceActs y(rows, cols, 16, 0);
          cuda::ActRef yref = y.ref;
          if (multiply)
            cuda::Multiply(xa.ref, xb.ref, yref, ko, nullptr);
          else
            cuda::Add(xa.ref, xb.ref, yref, ko, nullptr);
          MF_CUDA_CHECK(cudaDeviceSynchronize());
          const std::vector<uint8_t> codes = y.codes.Download(),
                                     scales = y.scales.Download();
          bool ok = yref.kx == ko;
          for (size_t n = 0; n < rows; ++n) {
            ok &= std::memcmp(codes.data() + n * cuda::ActCodeStride(cols, 16),
                              want.codes.data() + n * want.Ystride(),
                              cols * 2) == 0;
            ok &= std::memcmp(scales.data() + n * cuda::ActScaleStride(cols),
                              want.scales.data() + n * want.Sstride(),
                              cols / 32) == 0;
          }
          char what[96];
          (void)std::snprintf(what, sizeof(what), "device %s MF%d-A, MF%d-A",
                              multiply ? "multiply" : "add", wa, wb);
          Check(ok, what);
        }
      }
    }
  }
}

}  // namespace

int main() {
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("device: %s\n", prop.name);
  std::mt19937 g(20261230);
  TestEncoders(g);
  TestActsCasts(g);
  TestWeightCasts(g);
  TestLinear(g);
  TestLinearMfw(g);
  for (const int width : {8, 16}) {
    for (const size_t N : {size_t{3}, size_t{35}}) {
      TestSharedPlanes(g, device, width, N);
    }
    for (const size_t N : {size_t{1}, size_t{9}, size_t{32}, size_t{35}}) {
      TestGraphLinear(g, width, N);
    }
  }
  TestOps(g);
  std::printf("device codec: %zu checks, %s (%zu failures)\n", cases,
              fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
