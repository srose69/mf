// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// What the host side of the codec (codec.cu) and of the product on MF-A tensors
// (linear.cu) share: the workspace of a stream, the checks of a tensor, the
// launch sizes.
#ifndef MF_SRC_CUDA_CODEC_SUPPORT_CUH_
#define MF_SRC_CUDA_CODEC_SUPPORT_CUH_

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/cuda/codec/acts.cuh"
#include "mf/cuda/codec.hpp"

namespace mf::cuda::detail {

namespace kn = mf::cuda::kernels;

// The device memory of the calls on one stream of one device: the planes of
// the activations of a product, the sums of the rows, and the results that are
// read back. It grows and is never freed (the stream may outlive the library's
// teardown); the lock is held while a call enqueues its kernels, which then
// run in the order of the stream.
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
};

// Returns the workspace of the current device and `stream`.
inline Workspace& WorkspaceOf(cudaStream_t stream) {
  static std::mutex& registry_mutex = *new std::mutex;
  static auto& registry =
      *new std::map<std::pair<int, cudaStream_t>, Workspace*>;
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  const std::lock_guard<std::mutex> lock(registry_mutex);
  Workspace*& entry = registry[{device, stream}];
  if (entry == nullptr) {
    entry = new Workspace;
    MF_CUDA_CHECK(cudaMalloc(&entry->stats, sizeof(kn::CodecStats)));
  }
  return *entry;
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

}  // namespace mf::cuda::detail

#endif  // MF_SRC_CUDA_CODEC_SUPPORT_CUH_
