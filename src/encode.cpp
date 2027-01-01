// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the encoders of BSMF weights and MF8-A and MF16-A activations
// (mf/encode.hpp).
//
// The BSMF encoder scales a row by its largest block (the scale of the row and
// of the tensor are computed in double, as tests/reference/bsmf_bytes.py does),
// then chooses the range q of the tensor and the relative code of every block
// that minimize the squared error of the weights. That search runs in float32
// on the weights divided by the scale of their row (kernels/reference/
// bsmf_search.hpp, with the vector kernels of kernels/cpu/intel/encode), and
// gives the same bytes on every CPU and thread count; the elements are then the
// nearest nodes at the scales chosen. The squared error of the result is
// within rounding of that of the exhaustive search of the reference encoder.
#include "mf/encode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "mf/build_config.hpp"
#include "src/encode_tasks.hpp"
namespace mf {
namespace {
// Index of the nearest node: the number of midpoints below y
// (numpy.searchsorted, side "left"), so a value on a midpoint goes to the
// smaller node.
inline size_t Nearest(const double* mid, size_t nmid, double y) {
  return size_t(std::lower_bound(mid, mid + nmid, y) - mid);
}
template <class T>
void CheckFinite(const T* x, size_t n, const char* what) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(double(x[i])))
      throw std::invalid_argument(std::string(what) +
                                  ": non-finite value at index " +
                                  std::to_string(i));
}
void PutU32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
std::vector<double> Widen(const float* x, size_t n) { return {x, x + n}; }
// The bytes of a tensor: its header, then zeros up to `size`. The header is
// written outside the vector, which never starts empty.
std::vector<uint8_t> WithHeader(const uint8_t* head, size_t head_size,
                                size_t size) {
  std::vector<uint8_t> d(head, head + head_size);
  d.resize(size, 0);
  return d;
}
size_t Product(size_t a, size_t b, const char* what) {
  size_t r;
  if (__builtin_mul_overflow(a, b, &r))
    throw std::invalid_argument(std::string(what) +
                                ": the tensor is too large");
  return r;
}
}  // namespace

namespace {
// The tasks of the search: the vector ones on a CPU that has the instructions
// they were compiled for, the scalar ones otherwise (the same results).
const detail::BsmfEncodeKernels& EncodeKernels() {
  static const detail::BsmfEncodeKernels kKernels = [] {
#if MF_BUILT_INTEL
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
      return detail::IntelEncodeKernels();
    }
#endif
    return detail::MakeEncodeKernels<reference::ScalarKernels>();
  }();
  return kKernels;
}

// The range q that wins most often on the weights of language models, by width
// 4, 6, 8 and block 8, 16, 32. The search starts there, coarse to fine.
constexpr int kPriorRange[3][3] = {{7, 7, 7}, {6, 5, 5}, {5, 5, 5}};
constexpr int kRangeWindow = 2;  // Each side of the prior, to start with.
constexpr int kRangeMargin = 2;  // The best must be this far from the edge.
constexpr int kRangeStep = 2;    // Ranges added at an edge of the window.
// A second difference of the error over q, with steps of two, below this
// fraction of the error is a flat curve; the window then widens on both sides,
// up to kFlatExtensions times.
constexpr double kFlatCurvature = 0.002;
constexpr int kFlatExtensions = 1;
// A tensor with at most this many elements in blocks that are not zero is
// searched over every range: the error over q is noisy for few blocks.
constexpr size_t kAllRangesElements = size_t(1) << 16;
// A tensor with more than twice this many elements in blocks that are not zero
// chooses its range q on about this many.
constexpr size_t kSampleElements = size_t(1) << 19;

// A task of the search is a run of blocks of one row of about this many
// elements, whatever the block size and the number of threads.
constexpr size_t kSearchTaskElements = 8192;

constexpr int kRanges = reference::kSearchQCount;

// The search of the BSMF encoder over one tensor: the scales of the rows and of
// the tensor, the range q and the relative code of every block, and the bytes.
template <class T>
class BsmfSearch {
 public:
  // Computes the scales of the tensor `weights` (rows x cols, finite) for the
  // lattice of `steps` (profile U when null). With `parallel` false no thread
  // is started. Throws std::invalid_argument for a non-finite value, or a
  // tensor scale outside the float32 range.
  BsmfSearch(const T* weights, size_t rows, size_t cols, int width, int block,
             const uint8_t* steps, bool parallel)
      : weights_(weights),
        rows_(rows),
        cols_(cols),
        block_(size_t(block)),
        blocks_(cols / size_t(block)),
        parallel_(parallel),
        lattice_(steps ? MakeLattice(width, steps) : MakeLatticeU(width)),
        prior_(kPriorRange[width / 2 - 2][block / 16] -
               reference::kSearchQFirst) {
    const double top = double(lattice_.Top());
    // the block maxima over the top node give the scale of every row
    // (bsmf_bytes.encode: block_ideal * 6.0 / top, row_floor)
    std::vector<double> row_max(rows);
    std::vector<uint8_t> not_finite(rows, 0);
    std::vector<size_t> active_blocks(rows, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel_)
#endif
    for (size_t r = 0; r < rows; ++r) {
      double rm = 0;
      size_t active = 0;
      bool finite = true;
      for (size_t j = 0; j < blocks_; ++j) {
        double am = 0;
        for (size_t k = 0; k < block_; ++k) {
          const double a =
              std::fabs(double(weights[r * cols + j * block_ + k]));
          finite &= a <= std::numeric_limits<double>::max();
          am = std::max(am, a);
        }
        rm = std::max(rm, ((am / 6.0) * 6.0) / top);
        active += am > 0;
      }
      row_max[r] = rm;
      active_blocks[r] = active;
      not_finite[r] = finite ? 0 : 1;
    }
    if (std::find(not_finite.begin(), not_finite.end(), 1) !=
        not_finite.end()) {
      CheckFinite(weights, rows * cols, "EncodeBsmf");
    }
    active_elements_ =
        std::accumulate(active_blocks.begin(), active_blocks.end(), size_t{0}) *
        block_;
    double pmin = std::numeric_limits<double>::infinity();
    bool any = false;
    for (const double v : row_max)
      if (v > 0) {
        any = true;
        pmin = std::min(pmin, v);
      }
    double rmax = 0;
    for (double& v : row_max) {
      if (!(v > 0)) v = any ? pmin : 1.0;
      rmax = std::max(rmax, v);
    }
    double* scale = scale_;
    for (int i = 0; i < 256; ++i) scale[i] = double(kQ.q[i]);
    tensor_scale_ = float(rmax / scale[255]);
    if (!(tensor_scale_ > 0) || !std::isfinite(tensor_scale_))
      throw std::invalid_argument(
          "BSMF tensor scale is outside the positive finite float32 range");
    const double t64 = double(tensor_scale_);
    row_codes_.resize(rows);
    row_scale_.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
      const size_t c = std::min<size_t>(
          255, size_t(std::lower_bound(scale, scale + 256, row_max[r] / t64) -
                      scale));
      row_codes_[r] = uint8_t(c);
      row_scale_[r] = scale[c] * t64;
    }
    job_.weights = weights;
    job_.rows = rows;
    job_.cols = cols;
    job_.width = width;
    job_.block = block;
    job_.lattice = reference::MakeSearchLattice(lattice_);
    job_.row_scale = row_scale_.data();
    job_.range_codes = range_code_data_.data();
    run_ = std::max<size_t>(1, kSearchTaskElements / block_);
    runs_ = (blocks_ + run_ - 1) / run_;
    task_error_.resize(rows * runs_ * size_t(kRanges));
  }

  // Searches the range q and the codes. Returns the index of the range (q is
  // reference::kSearchQFirst + index) and its squared error in *error.
  //
  // Coarse to fine over q, on windows of consecutive ranges that one pass
  // searches together (the errors at the integers T of a block are shared): a
  // window around the prior, widened on the side where the best range is near
  // the edge (the error over q has two humps for some formats), and on both
  // sides where the curve is flat around the best (the second difference over
  // two steps is small against the error), which a ripple of the error could
  // hide. The sum over the tasks is in their order, so the result does not
  // depend on the number of threads.
  int Run(double* error) {
    int low = std::max(0, prior_ - kRangeWindow),
        high = std::min(kRanges, prior_ + kRangeWindow + 1);
    if (active_elements_ <= kAllRangesElements) {  // few blocks: every range
      low = 0;
      high = kRanges;
    }
    // A large tensor chooses its range q on a sample of its rows: the errors of
    // neighbouring ranges are paired on the same blocks, so their difference
    // does not need every block. The two ranges of the lowest error on the
    // sample are then searched on all the rows.
    const size_t stride = active_elements_ / kSampleElements;
    if (stride > 1) {
      row_active_.assign(rows_, 0);
      for (size_t r = 0; r < rows_; r += stride) row_active_[r] = 1;
      job_.row_active = row_active_.data();
    }
    Search(low, high - low);
    const auto best_in_window = [&] {
      int best = low;
      for (int k = low + 1; k < high; ++k)
        if (total_[k] < total_[best]) best = k;
      return best;
    };
    int flat_extensions = 0;
    for (;;) {
      const int best = best_in_window();
      if (best - low < kRangeMargin && low > 0) {
        const int first = std::max(0, low - kRangeStep);
        Search(first, low - first);
        low = first;
      } else if (high - 1 - best < kRangeMargin && high < kRanges) {
        const int last = std::min(kRanges, high + kRangeStep);
        Search(high, last - high);
        high = last;
      } else if (flat_extensions < kFlatExtensions &&
                 (low > 0 || high < kRanges) &&
                 total_[best - 2] + total_[best + 2] - 2 * total_[best] <
                     kFlatCurvature * total_[best]) {
        ++flat_extensions;
        const int first = std::max(0, low - kRangeStep),
                  last = std::min(kRanges, high + kRangeStep);
        if (first < low) Search(first, low - first);
        if (last > high) Search(high, last - high);
        low = first;
        high = last;
      } else {
        break;
      }
    }
    best_range_ = best_in_window();
    if (stride > 1) {
      // the two ranges of the lowest error on the sample are searched on all
      // the rows, and the lower of the two errors wins
      int second = best_range_ == low ? low + 1 : low;
      for (int k = low; k < high; ++k)
        if (k != best_range_ && total_[k] < total_[second]) second = k;
      job_.row_active = nullptr;
      Search(best_range_, 1);
      if (second < high) {
        Search(second, 1);
        if (total_[second] < total_[best_range_]) best_range_ = second;
      }
    }
    *error = total_[best_range_];
    return best_range_;
  }

  // Tries the codes of the scale of a row around the one that the rule of the
  // reference encoder gives (the smallest scale that holds the largest block of
  // the row within the top node), for the range that Run found: a code one step
  // away, and two where that step lowers the error. The codes of the blocks are
  // searched again at the scale tried, and a row keeps the code of the lowest
  // error, the rule's on a tie.
  void RefineRowCodes() {
    const int range = best_range_;
    const std::vector<uint8_t> base = row_codes_;
    std::vector<double> best_error = row_errors_[size_t(range)];
    std::vector<int> shift(rows_, 0);
    trial_codes_.assign(rows_ * blocks_, 0);
    hint_t_.assign(rows_ * blocks_, 0);
    trial_scale_ = row_scale_;
    row_active_.assign(rows_, 0);
    constexpr bool kFloat = std::is_same_v<T, float>;
    const detail::BsmfEncodeKernels& kernels = EncodeKernels();
    const detail::SearchFn search =
        kFloat ? kernels.search_float : kernels.search_double;
    const double tensor_scale = double(tensor_scale_);
    // tries the codes base + d of the rows for which `wanted` holds
    const auto try_shift = [&](int d, int wanted_shift) {
      size_t any = 0;
      for (size_t r = 0; r < rows_; ++r) {
        const int code = std::clamp(int(base[r]) + d, 0, 255);
        const bool use = shift[r] == wanted_shift && code != int(base[r]);
        row_active_[r] = use ? 1 : 0;
        if (use) {
          trial_scale_[r] = scale_[size_t(code)] * tensor_scale;
          SetHints(r, trial_scale_[r], range);
        }
        any += use ? 1 : 0;
      }
      if (any == 0) return;
      job_.first_range = range;
      job_.range_count = 1;
      job_.row_scale = trial_scale_.data();
      job_.row_active = row_active_.data();
      job_.hint_t = hint_t_.data();
      range_code_data_[size_t(range)] = trial_codes_.data();
      RunTasks(search);
      job_.row_scale = row_scale_.data();
      job_.row_active = nullptr;
      job_.hint_t = nullptr;
      uint8_t* chosen = range_codes_[size_t(range)].data();
      range_code_data_[size_t(range)] = chosen;
      const std::vector<double> errors = RowErrors(0);
      for (size_t r = 0; r < rows_; ++r) {
        if (row_active_[r] == 0 || !(errors[r] < best_error[r])) continue;
        best_error[r] = errors[r];
        shift[r] = d;
        row_codes_[r] = uint8_t(std::clamp(int(base[r]) + d, 0, 255));
        row_scale_[r] = trial_scale_[r];
        std::copy(trial_codes_.begin() + std::ptrdiff_t(r * blocks_),
                  trial_codes_.begin() + std::ptrdiff_t((r + 1) * blocks_),
                  chosen + r * blocks_);
      }
    };
    try_shift(-1, 0);
    try_shift(1, 0);
    try_shift(-2, -1);
    try_shift(2, 1);
    total_[range] = std::accumulate(best_error.begin(), best_error.end(), 0.0);
  }

  [[nodiscard]] float TensorScale() const { return tensor_scale_; }

  [[nodiscard]] const std::vector<uint8_t>& RowCodes() const {
    return row_codes_;
  }

  // Writes the relative codes and the elements of the range that Run found
  // into `relative` and `elements`, the regions of the bytes of `geometry`.
  // Every byte of them belongs to one row, so the rows are written in
  // parallel; a thread takes the 32 rows of a group, which share the cache
  // lines of the elements.
  void Emit(const BsmfGeometry& geometry, uint8_t* relative,
            uint8_t* elements) {
    job_.geometry = &geometry;
    job_.relative = relative;
    job_.elements = elements;
    job_.range_index = best_range_;
    constexpr bool kFloat = std::is_same_v<T, float>;
    const detail::BsmfEncodeKernels& kernels = EncodeKernels();
    const detail::EmitFn emit =
        kFloat ? kernels.emit_float : kernels.emit_double;
    const size_t groups = (rows_ + kGroupRows - 1) / kGroupRows;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (parallel_)
#endif
    for (size_t g = 0; g < groups; ++g) {
      for (size_t r = g * kGroupRows; r < std::min(rows_, (g + 1) * kGroupRows);
           ++r) {
        emit(job_, r);
      }
    }
  }

 private:
  // Sets the integer T to start the search of the blocks of the row r from at
  // the scale `scale` of the row: the T of the code chosen at the current scale
  // of the row, moved by the ratio of the two scales, which keeps the scale of
  // the block.
  void SetHints(size_t r, double scale, int range) {
    const reference::SearchTables& tables = reference::Tables();
    const uint8_t* chosen = range_codes_[size_t(range)].data() + r * blocks_;
    const double ratio = row_scale_[r] / scale;
    for (size_t j = 0; j < blocks_; ++j) {
      const double t = double(tables.t[range][chosen[j]]) * ratio;
      hint_t_[r * blocks_ + j] = uint16_t(std::clamp(std::lround(t), 1L, 256L));
    }
  }

  // Searches the ranges [first, first + count): the errors go to total_, and
  // the code of every block to range_codes_.
  void Search(int first, int count) {
    constexpr bool kFloat = std::is_same_v<T, float>;
    const detail::BsmfEncodeKernels& kernels = EncodeKernels();
    const detail::SearchFn search =
        kFloat ? kernels.search_float : kernels.search_double;
    job_.first_range = first;
    job_.range_count = count;
    for (int k = first; k < first + count; ++k) {
      range_codes_[size_t(k)].assign(rows_ * blocks_, 0);
      range_code_data_[size_t(k)] = range_codes_[size_t(k)].data();
    }
    RunTasks(search);
    const size_t tasks = rows_ * runs_;
    for (int k = 0; k < count; ++k) {
      double sum = 0;
      for (size_t i = 0; i < tasks; ++i)
        sum += task_error_[i * size_t(kRanges) + size_t(k)];
      total_[first + k] = sum;
      row_errors_[size_t(first) + size_t(k)] = RowErrors(k);
    }
  }

  // Runs the tasks of the ranges in job_ into task_error_.
  void RunTasks(detail::SearchFn search) {
    const size_t tasks = rows_ * runs_;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (parallel_)
#endif
    for (size_t i = 0; i < tasks; ++i) {
      const size_t begin = (i % runs_) * run_;
      search(job_, i / runs_, begin, std::min(blocks_, begin + run_),
             task_error_.data() + i * size_t(kRanges));
    }
  }

  // The squared error of every row at the range k of the last tasks run: the
  // sum over the tasks of the row in their order.
  [[nodiscard]] std::vector<double> RowErrors(int k) const {
    std::vector<double> errors(rows_, 0.0);
    for (size_t r = 0; r < rows_; ++r) {
      for (size_t run = 0; run < runs_; ++run) {
        errors[r] +=
            task_error_[(r * runs_ + run) * size_t(kRanges) + size_t(k)];
      }
    }
    return errors;
  }

  const T* weights_;
  size_t rows_, cols_, block_, blocks_;
  bool parallel_;
  ElementLattice lattice_;
  int prior_;
  size_t active_elements_ = 0, run_ = 1, runs_ = 1;
  float tensor_scale_ = 0;
  double scale_[256] = {};  // Q[c], the scales of the codes of the rows.
  std::vector<uint8_t> row_codes_;
  std::vector<double> row_scale_;
  // RefineRowCodes: the codes and scales of a shift tried, and its rows.
  std::vector<uint8_t> trial_codes_, row_active_;
  std::vector<uint16_t> hint_t_;
  std::vector<double> trial_scale_;
  std::array<std::vector<double>, kRanges> row_errors_;
  detail::BsmfEncodeJob job_;
  std::vector<double> task_error_;
  double total_[kRanges] = {};
  // the code that the search finds for every block, for each range it tries
  std::array<std::vector<uint8_t>, kRanges> range_codes_;
  std::array<uint8_t*, kRanges> range_code_data_{};
  int best_range_ = 0;
};

// Whether a table of steps stays within the largest lattice integer that the
// kernels take.
bool StepsFit(const std::vector<uint8_t>& steps, int width) {
  int sum = 0;
  // cppcheck-suppress useStlAlgorithm
  for (const uint8_t s : steps) sum += s;
  return kR(width) * sum - steps.back() <= MaxElement(width);
}

// The steps of the table `steps` with the step of the range g moved by `move`,
// or an empty table where it leaves 1 .. 255 or the lattice above the limit.
std::vector<uint8_t> MovedSteps(const std::vector<uint8_t>& steps, size_t g,
                                int move, int width) {
  const int step = int(steps[g]) + move;
  if (step < 1 || step > 255) return {};
  std::vector<uint8_t> moved = steps;
  moved[g] = uint8_t(step);
  return StepsFit(moved, width) ? moved : std::vector<uint8_t>{};
}

// The error of every table of `tables`, in parallel, one thread for each.
template <class F>
std::vector<double> ErrorsOf(const std::vector<std::vector<uint8_t>>& tables,
                             const F& error_of) {
  std::vector<double> errors(tables.size());
  const auto count = std::ptrdiff_t(tables.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (std::ptrdiff_t i = 0; i < count; ++i) {
    errors[size_t(i)] = error_of(tables[size_t(i)]);
  }
  return errors;
}

// Fit 1: every pass tries all the moves of all the ranges together, and keeps
// the best move of every range that lowers the error, all of them if together
// they lower it more than the best one does, and that one alone otherwise. It
// stops when a pass gives no move.
template <class F>
std::vector<uint8_t> FitTogether(int width, const F& error_of, double* error) {
  std::vector<uint8_t> best(size_t(kH(width)));
  StepsU(width, best.data());
  double best_error = error_of(best);
  for (int pass = 0; pass < 12; ++pass) {
    std::vector<std::vector<uint8_t>> tables;
    std::vector<size_t> range_of;
    for (size_t g = 0; g < best.size(); ++g) {
      for (const int move : {-2, -1, 1, 2}) {
        std::vector<uint8_t> moved = MovedSteps(best, g, move, width);
        if (moved.empty()) continue;
        tables.push_back(std::move(moved));
        range_of.push_back(g);
      }
    }
    const std::vector<double> errors = ErrorsOf(tables, error_of);
    std::vector<size_t> of_range(best.size(), tables.size());
    size_t single = tables.size();
    for (size_t i = 0; i < tables.size(); ++i) {
      if (!(errors[i] < best_error)) continue;
      size_t& at = of_range[range_of[i]];
      if (at == tables.size() || errors[i] < errors[at]) at = i;
      if (single == tables.size() || errors[i] < errors[single]) single = i;
    }
    if (single == tables.size()) break;
    std::vector<uint8_t> together = best;
    size_t kept = 0;
    for (size_t g = 0; g < best.size(); ++g) {
      if (of_range[g] == tables.size()) continue;
      together[g] = tables[of_range[g]][g];
      ++kept;
    }
    if (kept > 1 && StepsFit(together, width)) {
      const double joint = error_of(together);
      if (joint < errors[single]) {
        best = together;
        best_error = joint;
        continue;
      }
    }
    best = tables[single];
    best_error = errors[single];
  }
  *error = best_error;
  return best;
}

// Fit 2: one range at a time, in order; the four moves of a range are tried
// together and the best one that lowers the error is kept, for up to six
// passes over the ranges or until a pass gives none.
template <class F>
std::vector<uint8_t> FitByRange(int width, const F& error_of, double* error) {
  std::vector<uint8_t> best(size_t(kH(width)));
  StepsU(width, best.data());
  double best_error = error_of(best);
  for (int pass = 0; pass < 6; ++pass) {
    bool improved = false;
    for (size_t g = 0; g < best.size(); ++g) {
      std::vector<std::vector<uint8_t>> tables;
      for (const int move : {-2, -1, 1, 2}) {
        std::vector<uint8_t> moved = MovedSteps(best, g, move, width);
        if (!moved.empty()) tables.push_back(std::move(moved));
      }
      const std::vector<double> errors = ErrorsOf(tables, error_of);
      size_t pick = tables.size();
      for (size_t i = 0; i < tables.size(); ++i) {
        if (errors[i] < best_error &&
            (pick == tables.size() || errors[i] < errors[pick])) {
          pick = i;
        }
      }
      if (pick == tables.size()) continue;
      best = tables[pick];
      best_error = errors[pick];
      improved = true;
    }
    if (!improved) break;
  }
  *error = best_error;
  return best;
}

// The steps of profile Q for the weights: a search over integer steps from the
// steps of profile U, moves of 1 and 2 in either direction in one range at a
// time, on the squared error of the encoding of a sample of the weights (the
// first 32 rows and 512 columns). Two hill climbs, with different paths to
// different tables, run on the same error, and the table with the lower error
// is the result. The candidates of a step run in parallel, each on one thread.
template <class T>
std::vector<uint8_t> FitSteps(const T* W, size_t rows, size_t cols, int width,
                              int block) {
  const size_t sample_rows = std::min<size_t>(rows, 32),
               sample_cols = std::max<size_t>(
                   size_t(block),
                   std::min<size_t>(cols, 512) / size_t(block) * size_t(block));
  std::vector<double> sample(sample_rows * sample_cols);
  for (size_t r = 0; r < sample_rows; ++r)
    std::copy(W + r * cols, W + r * cols + sample_cols,
              sample.begin() + std::ptrdiff_t(r * sample_cols));
  const auto error_of = [&](const std::vector<uint8_t>& steps) {
    try {
      BsmfSearch<double> search(sample.data(), sample_rows, sample_cols, width,
                                block, steps.data(), false);
      double error = 0;
      search.Run(&error);
      return error;
    } catch (const std::invalid_argument&) {
      return std::numeric_limits<double>::infinity();
    }
  };
  double together_error = 0, by_range_error = 0;
  const std::vector<uint8_t> together =
      FitTogether(width, error_of, &together_error);
  const std::vector<uint8_t> by_range =
      FitByRange(width, error_of, &by_range_error);
  return by_range_error < together_error ? by_range : together;
}

template <class T>
std::vector<uint8_t> EncodeBsmfT(const T* W, size_t rows, size_t cols,
                                 int width, int block,
                                 const BsmfOptions& options) {
  if (width != 4 && width != 6 && width != 8)
    throw std::invalid_argument("EncodeBsmf: the width is 4, 6 or 8");
  if ((block != 8 && block != 16 && block != 32) || cols % size_t(block))
    throw std::invalid_argument(
        "EncodeBsmf: the block size is 8, 16 or 32 and divides cols");
  if (rows == 0 || cols == 0 || rows > 0xFFFFFFFFu)
    throw std::invalid_argument("EncodeBsmf: rows and cols must be positive");
  if (cols > kMaxCols)
    throw std::invalid_argument("EncodeBsmf: a row of more than 2^20 elements");
  const size_t n = Product(rows, cols, "EncodeBsmf");
  // the lattice of the elements: profile U, or the given or fitted steps
  std::vector<uint8_t> fitted;
  const uint8_t* steps = options.steps;
  if (steps == nullptr && options.profile == Profile::kQ) {
    CheckFinite(W, n, "EncodeBsmf");
    fitted = FitSteps(W, rows, cols, width, block);
    steps = fitted.data();
  }
  const Profile profile = steps ? Profile::kQ : Profile::kU;
  BsmfSearch<T> search(W, rows, cols, width, block, steps, true);
  double error = 0;
  const int range = search.Run(&error);
  search.RefineRowCodes();
  // the bytes (bsmf.hpp): header, row codes, relative codes, elements; the
  // geometry places every code
  const BsmfGeometry geometry(width, block, rows, cols, profile,
                              options.layout);
  std::vector<uint8_t> d = BlankBsmf(geometry, reference::kSearchQFirst + range,
                                     search.TensorScale(), steps);
  std::memcpy(d.data() + geometry.rowcode_offset, search.RowCodes().data(),
              rows);
  search.Emit(geometry, d.data() + geometry.relcode_offset,
              d.data() + geometry.elem_offset);
  return d;
}
}  // namespace

std::vector<uint8_t> EncodeBsmf(const double* W, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options) {
  return EncodeBsmfT(W, rows, cols, width, block, options);
}
std::vector<uint8_t> EncodeBsmf(const float* w, size_t rows, size_t cols,
                                int width, int block,
                                const BsmfOptions& options) {
  return EncodeBsmfT(w, rows, cols, width, block, options);
}

namespace {
// The nodes of MF8-U and their midpoints.
struct Mf8Nodes {
  double node[128] = {}, mid[127] = {};
  Mf8Nodes() {
    for (int m = 0; m < 128; ++m) node[m] = ElementK(8, uint32_t(m));
    for (int m = 0; m < 127; ++m) mid[m] = (node[m] + node[m + 1]) / 2;
  }
};
int CeilLog2(double r) {
  int e;
  const double f = std::frexp(r, &e);
  return f == 0.5 ? e - 1 : e;
}
// The header and the zeroed bytes of an activation tensor of w-bit codes (8:
// MF8-A, 16: MF16-A) with a scale byte per block of 32.
std::vector<uint8_t> ActHeader(size_t rows, size_t cols, int w, int kx,
                               const char* who) {
  const std::string name(who);
  if (rows == 0 || cols == 0 || rows > 0xFFFFFFFFu)
    throw std::invalid_argument(name + ": rows and cols must be positive");
  if (cols > kMaxCols)
    throw std::invalid_argument(name + ": a row of more than 2^20 elements");
  if (kx < -32768 || kx > 32767)
    throw std::invalid_argument(name + ": the exponent kx is a 16-bit integer");
  const size_t st = Align16(cols * size_t(w / 8)), sst = Align16(cols / 32);
  std::array<uint8_t, 16> head{'M', 'F', 'A', 'C', uint8_t(w), 1};
  const int16_t k16 = int16_t(kx);
  std::memcpy(head.data() + 6, &k16, 2);
  PutU32(head.data() + 8, uint32_t(rows));
  PutU32(head.data() + 12, uint32_t(cols));
  return WithHeader(head.data(), head.size(), head.size() + (st + sst) * rows);
}
}  // namespace

// The scale of a block is the smallest mu 2^x (mu = 8..15) not below amax / 182
// 2^-kx 32 (nothing clips; mu = 16 carries into x + 1); kx puts the smallest
// nonzero block at x = 0; x is clamped to 0..15; a zero block gets byte 0.
// Elements: y = |v| 32 / (mu 2^(x + kx)) against the midpoints of K.
namespace {
// The encoder with the exponent kx of the tensor, given or (auto) the one that
// puts the smallest nonzero block at x = 0.
std::vector<uint8_t> EncodeMf8aKx(const double* x, size_t rows, size_t cols,
                                  bool automatic, int kx_given) {
  if (cols % 32)
    throw std::invalid_argument("EncodeMf8a: MF8-A needs cols % 32 == 0");
  const size_t n = Product(rows, cols, "EncodeMf8a");
  CheckFinite(x, n, "EncodeMf8a");
  const size_t nblk = cols / 32, st = Align16(cols), sst = Align16(nblk);
  std::vector<double> q(rows * nblk);
  double qmin = 0;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      double am = 0;
      for (size_t k = 0; k < 32; ++k)
        am = std::max(am, std::fabs(x[i * cols + 32 * j + k]));
      q[i * nblk + j] = am * 32.0 / 182.0;
      if (am > 0 && (qmin == 0 || q[i * nblk + j] < qmin))
        qmin = q[i * nblk + j];
    }
  const int kx = automatic ? (qmin > 0 ? CeilLog2(qmin / 8.0) : 0) : kx_given;
  std::vector<uint8_t> d = ActHeader(rows, cols, 8, kx, "EncodeMf8a");
  static const Mf8Nodes kK;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      int mu = 8, xe = 0;
      if (q[i * nblk + j] > 0) {
        const double rr = std::ldexp(q[i * nblk + j], -kx);
        if (rr > 8) {
          int e;
          std::frexp(rr, &e);
          xe = std::max(0, e - 4);
          mu = int(std::ceil(std::ldexp(rr, -xe)));
          if (mu > 15) {
            mu = 8;
            ++xe;
          }
          if (mu < 8) mu = 8;
          if (xe > 15) {
            xe = 15;
            mu = 15;
          }
        }
      }
      d[16 + st * rows + i * sst + j] = uint8_t(8 * xe + (mu - 8));
      const double s = std::ldexp(double(mu), xe + kx);
      for (size_t k = 0; k < 32; ++k) {
        const double v = x[i * cols + 32 * j + k], y = std::fabs(v) * 32.0 / s;
        const int m = int(Nearest(kK.mid, 127, y));
        d[16 + i * st + 32 * j + k] =
            uint8_t(m | ((v < 0 && m > 0) ? 0x80 : 0));
      }
    }
  return d;
}
}  // namespace
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols) {
  return EncodeMf8aKx(x, rows, cols, true, 0);
}
std::vector<uint8_t> EncodeMf8a(const double* x, size_t rows, size_t cols,
                                int kx) {
  return EncodeMf8aKx(x, rows, cols, false, kx);
}
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols) {
  return EncodeMf8a(Widen(x, Product(rows, cols, "EncodeMf8a")).data(), rows,
                    cols);
}
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols,
                                int kx) {
  return EncodeMf8a(Widen(x, Product(rows, cols, "EncodeMf8a")).data(), rows,
                    cols, kx);
}

// MF16-A: a value is (+/-) K16(m) mu 2^x 2^(kx - 16). The block scale and the
// codes follow the rule of the MF16-A output of a product (formats/mf16a.hpp),
// on the exact binary value of the elements: v = mant 2^ex is the position num
// 2^E on the static lattice of MF16 (E = ex + 13 - kx), the byte of a block is
// the smallest scale that clips nothing (Mf16aNeed, the maximum over the
// elements), and the code the nearest node, ties toward the smaller magnitude
// (Mf16aCode). So an output of a product re-read as activations is its own
// encoding. Blocks below the byte 0 take it, blocks above the largest scale
// saturate (byte 127); kx is given, or (auto) the smallest one that puts every
// nonzero block at the byte 0 or above.
namespace {
struct Exact {
  int64_t mant;
  int e;
};  // v = mant 2^e, |mant| < 2^53
Exact SplitDouble(double v) {
  if (v == 0) return {0, 0};
  int e;
  const double f = std::frexp(v, &e);
  return {int64_t(std::ldexp(f, 53)), e - 53};
}
int BitLengthU64(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }
std::vector<uint8_t> EncodeMf16aKx(const double* x, size_t rows, size_t cols,
                                   bool automatic, int kx_given) {
  if (cols % 32)
    throw std::invalid_argument("EncodeMf16a: MF16-A needs cols % 32 == 0");
  const size_t n = Product(rows, cols, "EncodeMf16a");
  CheckFinite(x, n, "EncodeMf16a");
  const size_t nblk = cols / 32, st = Align16(cols * 2), sst = Align16(nblk);
  int kx = kx_given;
  if (automatic) {  // the smallest nonzero block at the byte 0: amax <= 8 Kmax
                    // 2^(kx - 16)
    double qmin = 0;
    for (size_t i = 0; i < rows * nblk; ++i) {
      double am = 0;
      for (size_t k = 0; k < 32; ++k)
        am = std::max(am, std::fabs(x[i * 32 + k]));
      const double q = am * 65536.0 / double(kMf16Kmax);
      if (am > 0 && (qmin == 0 || q < qmin)) qmin = q;
    }
    kx = qmin > 0 ? CeilLog2(qmin / 8.0) : 0;
  }
  std::vector<uint8_t> d = ActHeader(rows, cols, 16, kx, "EncodeMf16a");
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < nblk; ++j) {
      const double* v = x + i * cols + 32 * j;
      Exact p[32];
      int emin = INT32_MAX, top = INT32_MIN;  // E of an element: ex + 13 - kx
      for (size_t k = 0; k < 32; ++k) {
        p[k] = SplitDouble(v[k]);
        if (p[k].mant == 0) continue;
        const int ek = p[k].e + 13 - kx;
        emin = std::min(emin, ek);
        top = std::max(top, ek + BitLengthU64(uint64_t(std::llabs(p[k].mant))));
      }
      uint8_t* codes = d.data() + 16 + i * st + 64 * j;
      uint8_t* scale = d.data() + 16 + st * rows + i * sst + j;
      if (top == INT32_MIN) {
        *scale = 0;
        continue;
      }  // an all-zero block: byte 0, codes 0
      const int Eb =
          std::max(emin, top - 70);  // common exponent: num < 2^70; what lies
                                     // below is far under half a node
      i128 num[32];
      uint32_t c = 0;
      for (size_t k = 0; k < 32; ++k) {
        const int sh = p[k].e + 13 - kx - Eb;
        const uint64_t a = uint64_t(std::llabs(p[k].mant));
        const u128 m =
            sh >= 0 ? u128(a) << sh : (-sh >= 64 ? u128(0) : u128(a >> -sh));
        num[k] = p[k].mant < 0 ? -i128(m) : i128(m);
        c = std::max(c, Mf16aNeed(m, Eb + 3));
      }
      *scale = uint8_t(c);
      for (size_t k = 0; k < 32; ++k) {
        const uint16_t code = Mf16aCode(num[k], Eb, c);
        std::memcpy(codes + 2 * k, &code, 2);
      }
    }
  return d;
}
}  // namespace
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols) {
  return EncodeMf16aKx(x, rows, cols, true, 0);
}
std::vector<uint8_t> EncodeMf16a(const double* x, size_t rows, size_t cols,
                                 int kx) {
  return EncodeMf16aKx(x, rows, cols, false, kx);
}
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols) {
  return EncodeMf16a(Widen(x, Product(rows, cols, "EncodeMf16a")).data(), rows,
                     cols);
}
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols,
                                 int kx) {
  return EncodeMf16a(Widen(x, Product(rows, cols, "EncodeMf16a")).data(), rows,
                     cols, kx);
}

void DecodeActs(const ActView& x, float* out) {
  const Lut lut = MakeLut(8);
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t k = 0; k < x.cols; ++k) {
      const uint32_t c = x.Code(i, k);
      const int64_t K =
          x.w == 16 ? int64_t(Mf16K(c & 0x7FFFu)) * ((c & 0x8000u) ? -1 : 1)
                    : int64_t(lut.v[c]);
      const int64_t mm = int64_t(Mf8aMm(x.scale[i * x.sstride + k / 32]));
      out[i * x.cols + k] =
          std::ldexp(float(K * mm), x.kx - (x.w == 16 ? 16 : 5));
    }
}
}  // namespace mf
