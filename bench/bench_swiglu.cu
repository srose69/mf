// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Speed of SwiGLU on MF16-A tensors on the device (kernels/cuda/ops/swiglu.cuh)
// against a kernel that only moves the same bytes (the floor of the memory
// system).
//
//   CUDA_VISIBLE_DEVICES=<id> bench_swiglu [rows=LIST] [cols=N]
//
// The tensors are N(0, 1) encoded as MF16-A: rows x cols (default 1024, 4096
// and 16384 rows of 4096). The time is the best of several timings of a batch
// of launches; GB/s counts the bytes of the two inputs and of the output (codes
// and scale bytes).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/cuda/ops/swiglu.cuh"
#include "kernels/reference/sigmoid.hpp"
#include "mf/encode.hpp"

namespace dev = mf::cuda::kernels;

namespace {

constexpr int kBatch = 20;
constexpr int kTimings = 9;

// Reads the codes of both inputs and writes 16 bytes per thread: the traffic of
// SwiGlu with no arithmetic.
__global__ void MoveBytes(const uint4* gate, const uint4* up, size_t count,
                          uint4* out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint4 a = gate[i], b = up[i];
  out[i] = make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

template <class Launch>
float BestMilliseconds(const Launch& launch) {
  cudaEvent_t begin, end;
  MF_CUDA_CHECK(cudaEventCreate(&begin));
  MF_CUDA_CHECK(cudaEventCreate(&end));
  for (int i = 0; i < 3; ++i) launch();
  float best = 1e30f;
  for (int t = 0; t < kTimings; ++t) {
    MF_CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < kBatch; ++i) launch();
    MF_CUDA_CHECK(cudaEventRecord(end));
    MF_CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0;
    MF_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    best = std::min(best, ms / kBatch);
  }
  MF_CUDA_CHECK(cudaEventDestroy(begin));
  MF_CUDA_CHECK(cudaEventDestroy(end));
  return best;
}

// A tensor of the rows x cols values encoded as MF16-A, in device memory (the
// codes and the scale bytes, as many rows as asked: the rows of the sample are
// repeated).
struct DeviceTensor {
  uint8_t *codes = nullptr, *scales = nullptr;
  dev::ActStrides strides{};
  int exponent = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<size_t> row_counts = {1024, 4096, 16384};
  size_t cols = 4096;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "rows=", 5) == 0) {
      row_counts.clear();
      for (char* p = argv[i] + 5; *p != 0;) {
        row_counts.push_back(std::strtoul(p, &p, 10));
        if (*p == ',') ++p;
      }
    } else if (std::strncmp(argv[i], "cols=", 5) == 0) {
      cols = std::strtoul(argv[i] + 5, nullptr, 10);
    }
  }
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  MF_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  std::printf("device: %s, %d SMs, %.0f MHz\n", properties.name,
              properties.multiProcessorCount, properties.clockRate / 1e3);
  const size_t sample_rows = 1024;
  std::mt19937 g(1);
  std::normal_distribution<float> normal(0, 1);
  std::vector<float> a(sample_rows * cols), b(sample_rows * cols);
  for (float& v : a) v = normal(g);
  for (float& v : b) v = normal(g);
  const std::vector<uint8_t> gate_bytes =
      mf::EncodeMf16a(a.data(), sample_rows, cols);
  const std::vector<uint8_t> up_bytes =
      mf::EncodeMf16a(b.data(), sample_rows, cols);
  const mf::ActView gate_view =
      mf::ParseAct(gate_bytes.data(), gate_bytes.size());
  const mf::ActView up_view = mf::ParseAct(up_bytes.data(), up_bytes.size());
  // The output scale the reference chooses for the sample.
  std::vector<uint16_t> sample_codes(sample_rows * mf::Mf16aYstride(cols));
  std::vector<uint8_t> sample_scales(sample_rows * mf::Mf16aSstride(cols));
  mf::Out sample_out;
  sample_out.code = sample_codes.data();
  sample_out.scale = sample_scales.data();
  sample_out.ystride = mf::Mf16aYstride(cols);
  sample_out.sstride = mf::Mf16aSstride(cols);
  int ko = 0;
  mf::reference::SwiGlu(gate_view, up_view, mf::reference::kAutoOutputScale,
                        sample_out, &ko);
  const size_t code_row = gate_view.stride, scale_row = gate_view.sstride;
  const size_t out_code_row = mf::Mf16aYstride(cols) * 2,
               out_scale_row = mf::Mf16aSstride(cols);
  for (const size_t rows : row_counts) {
    auto upload = [&](const mf::ActView& view, uint8_t** codes,
                      uint8_t** scales) {
      MF_CUDA_CHECK(cudaMalloc(codes, rows * code_row));
      MF_CUDA_CHECK(cudaMalloc(scales, rows * scale_row));
      for (size_t r = 0; r < rows; r += sample_rows) {
        const size_t n = std::min(sample_rows, rows - r);
        MF_CUDA_CHECK(cudaMemcpy(*codes + r * code_row, view.codes,
                                 n * code_row, cudaMemcpyHostToDevice));
        MF_CUDA_CHECK(cudaMemcpy(*scales + r * scale_row, view.scale,
                                 n * scale_row, cudaMemcpyHostToDevice));
      }
    };
    uint8_t *gc, *gs, *uc, *us, *oc, *os;
    upload(gate_view, &gc, &gs);
    upload(up_view, &uc, &us);
    MF_CUDA_CHECK(cudaMalloc(&oc, rows * out_code_row));
    MF_CUDA_CHECK(cudaMalloc(&os, rows * out_scale_row));
    const dev::Operand gate{gc, gs, dev::ActStrides{code_row, scale_row},
                            gate_view.kx - 16};
    const dev::Operand up{uc, us, dev::ActStrides{code_row, scale_row},
                          up_view.kx - 16};
    const dev::ActStrides out_strides{out_code_row, out_scale_row};
    const size_t threads = rows * cols / 8;
    const unsigned blocks = unsigned((threads + dev::kElementwiseThreads - 1) /
                                     dev::kElementwiseThreads);
    const dim3 grid = dev::ElementwiseGrid(rows, cols);
    const float chain = BestMilliseconds([&] {
      dev::SwiGlu<16, 16><<<grid, dev::kElementwiseThreads>>>(
          gate, up, rows, cols, ko, oc, os, out_strides, nullptr);
    });
    const float silu = BestMilliseconds([&] {
      dev::SwiGlu<16, 0><<<grid, dev::kElementwiseThreads>>>(
          gate, up, rows, cols, ko, oc, os, out_strides, nullptr);
    });
    const float move = BestMilliseconds([&] {
      MoveBytes<<<blocks, 256>>>(reinterpret_cast<const uint4*>(gc),
                                 reinterpret_cast<const uint4*>(uc), threads,
                                 reinterpret_cast<uint4*>(oc));
    });
    // The probe builds of the kernel (helpers/USAGE.md): the memory path has
    // no arithmetic, the compute path no loads from global memory.
    const float memory_path = BestMilliseconds([&] {
      dev::SwiGlu<16, 16, dev::kElementwiseNoCompute>
          <<<grid, dev::kElementwiseThreads>>>(gate, up, rows, cols, ko, oc, os,
                                               out_strides, nullptr);
    });
    const float compute_path = BestMilliseconds([&] {
      dev::SwiGlu<16, 16, dev::kElementwiseNoMemory>
          <<<grid, dev::kElementwiseThreads>>>(gate, up, rows, cols, ko, oc, os,
                                               out_strides, nullptr);
    });
    MF_CUDA_CHECK(cudaGetLastError());
    const double elements = double(rows) * double(cols);
    const double bytes_swiglu =
        elements * 2 * 3 + 3 * double(rows) * double(cols) / 32;
    const double bytes_silu =
        elements * 2 * 2 + 2 * double(rows) * double(cols) / 32;
    std::printf("%6zu x %zu\n", rows, cols);
    std::printf("  SwiGLU  %7.3f ms  %6.1f GB/s  %6.2f G elements/s\n", chain,
                bytes_swiglu / (chain * 1e-3) / 1e9,
                elements / (chain * 1e-3) / 1e9);
    std::printf("  SiLU    %7.3f ms  %6.1f GB/s  %6.2f G elements/s\n", silu,
                bytes_silu / (silu * 1e-3) / 1e9,
                elements / (silu * 1e-3) / 1e9);
    std::printf(
        "  floor   %7.3f ms  %6.1f GB/s (the bytes of SwiGLU moved, "
        "no arithmetic)\n",
        move, bytes_swiglu / (move * 1e-3) / 1e9);
    // The share of the shorter path that runs under the longer one.
    const float overlap = (memory_path + compute_path - chain) /
                          std::min(memory_path, compute_path);
    std::printf(
        "  probes  memory path %6.3f ms | compute path %6.3f ms | kernel "
        "%6.3f ms | overlap %.0f %%\n",
        memory_path, compute_path, chain, 100 * overlap);
    cudaFree(gc);
    cudaFree(gs);
    cudaFree(uc);
    cudaFree(us);
    cudaFree(oc);
    cudaFree(os);
  }
  cudaFuncAttributes attributes{};
  MF_CUDA_CHECK(cudaFuncGetAttributes(&attributes, dev::SwiGlu<16, 16>));
  std::printf(
      "SwiGlu<16, 16>: %d registers, %zu bytes of local memory, "
      "%zu bytes of constant memory\n",
      attributes.numRegs, attributes.localSizeBytes, attributes.constSizeBytes);
  return 0;
}
