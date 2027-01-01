// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// What the host side of the codec (codec.cu) and of the product on MF-A tensors
// (linear.cu) share: the workspace of a stream, the checks of a tensor, the
// launch sizes.
#ifndef MF_SRC_CUDA_CODEC_SUPPORT_CUH_
#define MF_SRC_CUDA_CODEC_SUPPORT_CUH_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/ops/arith.cuh"
#include "mf/cuda/codec.hpp"

namespace mf::cuda::detail {

namespace kn = mf::cuda::kernels;

void TrimCoreScratch();

// The device memory of the calls on one stream of one device: the planes of
// the activations of a product, the sums of the rows, and the results that are
// read back. The lock is held while a call enqueues its kernels, which run in
// the order of the stream. The cache can be released after device work ends.
struct Workspace {
  std::mutex mutex;
  uint8_t* buffer = nullptr;
  size_t size = 0;
  kn::CodecStats* stats = nullptr;

  // Returns `bytes` of device memory, valid until the next call of Reserve.
  uint8_t* Reserve(size_t bytes) {
    if (bytes > size) {
      if (buffer != nullptr) MF_CUDA_CHECK(cudaFree(buffer));
      buffer = nullptr;
      size = 0;
      MF_CUDA_CHECK(cudaMalloc(&buffer, bytes));
      size = bytes;
    }
    return buffer;
  }

  void Release() {
    if (buffer != nullptr) {
      MF_CUDA_CHECK(cudaFree(buffer));
      buffer = nullptr;
      size = 0;
    }
    if (stats != nullptr) {
      MF_CUDA_CHECK(cudaFree(stats));
      stats = nullptr;
    }
  }
};

struct WorkspaceCache {
  // Share the gate while enqueuing work. Trimming takes it exclusively and
  // waits for that device before returning cached storage to CUDA.
  std::shared_mutex gate;
  std::mutex mutex;
  std::map<std::pair<unsigned long long, uint64_t>, std::unique_ptr<Workspace>>
      entries;
};

inline WorkspaceCache& Cache(int device) {
  // The CUDA runtime may already have shut down at static destruction.
  static auto& devices = *new std::map<int, WorkspaceCache>;
  static std::mutex mutex;
  // Device entries stay put even when their stream workspaces are trimmed.
  thread_local int last_device = -1;
  thread_local WorkspaceCache* last_cache = nullptr;
  if (last_cache == nullptr || last_device != device) {
    const std::lock_guard<std::mutex> lock(mutex);
    last_cache = &devices[device];
    last_device = device;
  }
  return *last_cache;
}

inline uint64_t StreamThread(cudaStream_t stream) {
  if (stream != cudaStreamPerThread
#ifdef __CUDA_API_PER_THREAD_DEFAULT_STREAM
      && stream != nullptr
#endif
  ) {
    return 0;
  }
  static std::atomic<uint64_t> next{1};
  thread_local const uint64_t id = next.fetch_add(1, std::memory_order_relaxed);
  return id;
}

struct WorkspaceLease {
  std::shared_lock<std::shared_mutex> gate;
  Workspace* workspace;
};

// A stream ID distinguishes a new CUDA stream from a destroyed stream whose
// handle gets reused before its work completes.
inline WorkspaceLease WorkspaceOf(cudaStream_t stream) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  MF_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) {
    throw std::runtime_error(
        "CUDA MF stream workspaces cannot be used in graph capture");
  }
  int device = 0;
  unsigned long long stream_id = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  MF_CUDA_CHECK(cudaStreamGetId(stream, &stream_id));
  WorkspaceCache& cache = Cache(device);
  std::shared_lock<std::shared_mutex> gate(cache.gate);
  const auto key = std::pair{stream_id, StreamThread(stream)};
  const std::lock_guard<std::mutex> lock(cache.mutex);
  auto& entry = cache.entries[key];
  if (!entry) {
    auto workspace = std::make_unique<Workspace>();
    MF_CUDA_CHECK(cudaMalloc(&workspace->stats, sizeof(kn::CodecStats)));
    entry = std::move(workspace);
  }
  return {std::move(gate), entry.get()};
}

// Returns the blocks of kn::kCodecThreads threads that cover `count` threads.
inline unsigned BlocksFor(size_t count) {
  return static_cast<unsigned>((count + kn::kCodecThreads - 1) /
                               kn::kCodecThreads);
}

// Throws unless `x` is a tensor of the library; `whole_blocks`: its rows are
// whole blocks of 32 (the operands of a product), not the partial last block of
// an output.
inline void CheckTensor(const ActRef& x, const char* who,
                        bool whole_blocks = true) {
  if (x.codes == nullptr || x.scales == nullptr || x.rows == 0 || x.cols == 0 ||
      (whole_blocks && x.cols % 32 != 0) || (x.width != 8 && x.width != 16) ||
      x.kx < -32768 || x.kx > 32767) {
    throw std::invalid_argument(
        std::string(who) +
        ": an MF-A tensor of rows x cols values (cols % 32"
        " == 0) with its codes and scale bytes is needed");
  }
}

inline kn::ActStrides StridesOf(const ActRef& x) {
  return {ActCodeStride(x.cols, x.width), ActScaleStride(x.cols)};
}

// The exponent kx - h of the values of a tensor of `width` bits.
inline int ValueExponent(const ActRef& t) {
  return t.kx - (t.width == 16 ? 16 : 5);
}

inline kn::Operand OperandOf(const ActRef& t) {
  return kn::Operand{static_cast<const uint8_t*>(t.codes), t.scales,
                     detail::StridesOf(t), ValueExponent(t)};
}

inline void CheckOperands(const ActRef& a, const ActRef& b, const ActRef& y,
                          const char* who) {
  detail::CheckTensor(a, who);
  detail::CheckTensor(b, who);
  if (a.rows != b.rows || a.cols != b.cols || y.rows != a.rows ||
      y.cols != a.cols || y.width != 16 || y.codes == nullptr ||
      y.scales == nullptr) {
    throw std::invalid_argument(
        std::string(who) +
        ": the operands and the MF16-A result have the same rows x cols");
  }
}

}  // namespace mf::cuda::detail

#endif  // MF_SRC_CUDA_CODEC_SUPPORT_CUH_
