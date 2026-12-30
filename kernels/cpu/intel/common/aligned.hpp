// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The 64-byte aligned scratch buffers of the kernels.
#ifndef MF_KERNELS_CPU_INTEL_COMMON_ALIGNED_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_ALIGNED_HPP_

#include <immintrin.h>

#include <cstddef>
#include <new>

namespace mf::intel {

// Owns a buffer of the given size aligned to a cache line. The buffer is
// not initialized. The constructor throws std::bad_alloc when the allocation
// fails; a size of zero gives a buffer of one cache line.
class Aligned {
 public:
  explicit Aligned(size_t bytes)
      : data_(_mm_malloc(bytes != 0 ? bytes : kLine, kLine)) {
    if (data_ == nullptr) throw std::bad_alloc();
  }
  ~Aligned() { _mm_free(data_); }

  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
  Aligned(Aligned&&) = delete;
  Aligned& operator=(Aligned&&) = delete;

  // Returns the start of the buffer as a pointer to `T`.
  template <class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data_);
  }

 private:
  static constexpr size_t kLine = 64;

  void* data_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_ALIGNED_HPP_
