// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tasks of the BSMF encoder over the kernels of the search
// (kernels/reference/bsmf_search.hpp): the error of every range q over a run of
// blocks of a row, and the relative codes and elements of a row for the range
// chosen. The tasks are templates on the kernels, so that the scalar ones and
// the vector ones (src/cpu/encode_intel.cpp) are compiled in the files that
// have the instructions for them.
#ifndef MF_SRC_ENCODE_TASKS_HPP_
#define MF_SRC_ENCODE_TASKS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/reference/bsmf_search.hpp"
#include "mf/build_config.hpp"
#include "mf/formats/bsmf.hpp"

namespace mf::detail {

// One tensor to encode: its weights, the scales of its rows and the lattice.
struct BsmfEncodeJob {
  const void* weights = nullptr;
  size_t rows = 0, cols = 0;
  int width = 0, block = 0;
  reference::SearchLattice lattice;
  const double* row_scale = nullptr;  // Rhat of every row.
  // The rows that SearchTask computes, when it is not null; the others give 0.
  const uint8_t* row_active = nullptr;
  // The integer T to start the search of every block from (rows x blocks), or
  // null to start from what is known or from the scale that holds the block.
  const uint16_t* hint_t = nullptr;
  // The regions of the bytes that EmitRow writes, and the range to write.
  const BsmfGeometry* geometry = nullptr;
  uint8_t* relative = nullptr;
  uint8_t* elements = nullptr;
  int range_index = 0;
  // The ranges (indices into reference::Tables) that SearchTask computes.
  int first_range = 0, range_count = 0;
  // The code of every block (rows x blocks) that SearchTask found for a range,
  // for the ranges it has computed: EmitRow reads them for the range chosen.
  uint8_t* const* range_codes = nullptr;
};

// error[i] = the squared error of the blocks [first, last) of `row` for the
// range index first_range + i of the job, in the units of the weights.
using SearchFn = void (*)(const BsmfEncodeJob&, size_t row, size_t first,
                          size_t last, double* error);
// Writes the relative codes and the elements of `row`.
using EmitFn = void (*)(const BsmfEncodeJob&, size_t row);

// The tasks for float32 and float64 weights.
struct BsmfEncodeKernels {
  SearchFn search_float = nullptr, search_double = nullptr;
  EmitFn emit_float = nullptr, emit_double = nullptr;
};

// The helpers below are templates on the kernels `K` even where they do not use
// them: the scalar tasks and the vector tasks are compiled in different files,
// and a helper that both used as one function could be the copy built for
// AVX2 in a program on a CPU that has none.

// a[i] = |w[i]| / Rhat as a float32.
template <class K, class T>
void Normalize(const T* w, size_t n, double inverse, float* a) {
  for (size_t i = 0; i < n; ++i) {
    a[i] = float(std::fabs(double(w[i])) * inverse);
  }
}

template <class K>
float LargestOf(const float* a, int n) {
  float m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, a[i]);
  return m;
}

template <class K, class T>
void SearchTask(const BsmfEncodeJob& job, size_t row, size_t first, size_t last,
                double* error) {
  if (job.row_active != nullptr && job.row_active[row] == 0) {
    std::fill(error, error + job.range_count, 0.0);
    return;
  }
  const int b = job.block;
  const size_t count = (last - first) * size_t(b);
  // one access to each thread-local object: in a shared library every access
  // calls a function
  thread_local std::vector<float> scratch;
  reference::SearchMemo memo;
  std::vector<float>& a = scratch;
  a.resize(count);
  const double rhat = job.row_scale[row];
  const size_t blocks = job.cols / size_t(b);
  const float* const base = a.data();
  Normalize<K>(
      static_cast<const T*>(job.weights) + row * job.cols + first * size_t(b),
      count, 1.0 / rhat, a.data());
  const auto prepared = K::Prepare(job.lattice);
  const reference::SearchTables& tables = reference::Tables();
  double sum[reference::kSearchQCount] = {};
  const int range_end = job.first_range + job.range_count;
  for (size_t j = 0; j < last - first; ++j) {
    const float* block = base + j * size_t(b);
    const float amax = LargestOf<K>(block, b);
    if (!(amax > 0)) continue;
    ++memo.epoch;
    const int hint =
        job.hint_t != nullptr ? job.hint_t[row * blocks + first + j] : 0;
    // the ranges from the middle outward: the errors that the first ones leave
    // in the memo start the search of the others near their best code
    const auto search_range = [&](int i) {
      float best;
      const int code = reference::SearchCode<K>(
          block, b, amax, job.lattice, prepared, tables, i, &memo, &best, hint);
      job.range_codes[i][row * blocks + first + j] = uint8_t(code);
      sum[i] += double(best);
    };
    for (int i = job.first_range; i < range_end; ++i) search_range(i);
  }
  for (int i = 0; i < job.range_count; ++i) {
    error[i] = sum[job.first_range + i] * rhat * rhat;
  }
}

template <class K, class T>
void EmitRow(const BsmfEncodeJob& job, size_t row) {
  const int b = job.block, width = job.width;
  const size_t nb = job.cols / size_t(b), chunks = job.geometry->chunks;
  thread_local std::vector<float> scratch;
  thread_local std::vector<uint8_t> scratch_codes;
  std::vector<float>& a = scratch;
  std::vector<uint8_t>& codes = scratch_codes;
  a.resize(job.cols);
  codes.assign(chunks * 32, 0);
  const T* w = static_cast<const T*>(job.weights) + row * job.cols;
  Normalize<K>(w, job.cols, 1.0 / job.row_scale[row], a.data());
  const auto prepared = K::Prepare(job.lattice);
  const reference::SearchTables& tables = reference::Tables();
  const int32_t* table = tables.t[job.range_index];
  const uint8_t* chosen = job.range_codes[job.range_index] + row * nb;
  const uint8_t sign = uint8_t(1u << (width - 1));
  for (size_t j = 0; j < nb; ++j) {
    const float* block = a.data() + j * size_t(b);
    const T* source = w + j * size_t(b);
    uint8_t* out = codes.data() + j * size_t(b);
    if (LargestOf<K>(block, b) > 0) {
      int32_t index[32];
      K::BlockIndex(block, b, tables.inverse_scale[table[chosen[j]]], prepared,
                    index);
      for (int i = 0; i < b; ++i) out[i] = uint8_t(index[i]);
    }
    for (int i = 0; i < b; ++i) {
      out[i] = uint8_t(out[i] | (sign & uint8_t(-int(source[i] < 0))));
    }
    job.geometry->WriteRel(job.relative, row, j, chosen[j]);
  }
  // the dword d of chunk c is `stride` dwords after the dword d - 1
  const size_t stride = job.geometry->layout == Layout::kLane ? 1 : 32;
  uint32_t dwords[9] = {};
  for (size_t c = 0; c < chunks; ++c) {
    K::PackChunk(codes.data() + c * 32, width, dwords);
    const size_t first =
        ElementDwordIndex(width, job.geometry->layout, chunks, row, c, 0);
    for (int d = 0; d < width; ++d) {
      std::memcpy(job.elements + 4 * (first + size_t(d) * stride), &dwords[d],
                  4);
    }
  }
}

// The tasks over the kernels `K`.
template <class K>
BsmfEncodeKernels MakeEncodeKernels() {
  BsmfEncodeKernels k;
  k.search_float = &SearchTask<K, float>;
  k.search_double = &SearchTask<K, double>;
  k.emit_float = &EmitRow<K, float>;
  k.emit_double = &EmitRow<K, double>;
  return k;
}

#if MF_BUILT_INTEL
// The tasks over the AVX2 kernels (src/cpu/encode_intel.cpp). The CPU must have
// AVX2 and FMA.
BsmfEncodeKernels IntelEncodeKernels();
#endif

}  // namespace mf::detail

#endif  // MF_SRC_ENCODE_TASKS_HPP_
