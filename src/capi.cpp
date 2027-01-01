// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the C interface (mf/mf.h) over the C++ library.
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "kernels/reference/ops.hpp"
#include "mf/encode.hpp"
#include "mf/gemm.hpp"
#include "mf/mf.h"
#include "mf/ops.hpp"
#include "src/capi_convert.hpp"
#include "src/capi_tensor.hpp"
#if MF_BUILT_CUDA
#include "mf/cuda.hpp"
#include "mf/cuda/codec.hpp"
#endif

struct mf_weights {
  std::vector<uint8_t> bytes;
  mf::BsmfView view;
  mutable std::once_flag bound_once;
  mutable double bound = 0;  // WeightBound of the weights (the output scale of
                             // mf_linear), computed on first use
#if MF_BUILT_CUDA
  std::mutex m;
  std::map<int, std::unique_ptr<mf::cuda::DeviceWeights>>
      dev;  // the copies on the devices it ran on
#endif
};
struct mf_acts {
  std::vector<uint8_t> bytes;
  mf::ActView view;
};

namespace {
// The message of the last failed call of this thread.
std::string& LastError() {
  thread_local std::string message;
  return message;
}
// Runs f and maps its exceptions to a status; `invalid` is the status of
// std::invalid_argument (MF_ERROR_FORMAT for the parsers).
template <class F>
mf_status Guard(const F& f, mf_status invalid = MF_ERROR_ARGUMENT) {
  try {
    f();
    LastError().clear();
    return MF_OK;
  } catch (const mf::NotBuiltError& e) {
    LastError() = e.what();
    return MF_ERROR_NOT_BUILT;
  } catch (const std::invalid_argument& e) {
    LastError() = e.what();
    return invalid;
  } catch (const std::bad_alloc&) {
    LastError() = "out of memory";
    return MF_ERROR_MEMORY;
  } catch (const std::runtime_error& e) {
    LastError() = e.what();
    return std::strncmp(e.what(), "CUDA", 4) == 0 ||
                   std::strstr(e.what(), "mf::cuda")
               ? MF_ERROR_CUDA
               : MF_ERROR_INTERNAL;
  } catch (const std::exception& e) {
    LastError() = e.what();
    return MF_ERROR_INTERNAL;
  } catch (...) {
    LastError() = "unknown error";
    return MF_ERROR_INTERNAL;
  }
}
// Throws if the argument is a null pointer; a template so that a pointer to a
// pointer (an output parameter) needs no conversion to void*.
template <class T>
void Need(const T* p, const char* what) {
  if (p == nullptr) throw std::invalid_argument(std::string(what) + " is NULL");
}
mf_weights* MakeWeights(std::vector<uint8_t>&& b) {
  auto w = std::make_unique<mf_weights>();
  w->bytes = std::move(b);
  w->view = mf::ParseBsmf(w->bytes.data(), w->bytes.size());
  return w.release();
}
mf_acts* MakeActs(std::vector<uint8_t>&& b) {
  auto x = std::make_unique<mf_acts>();
  x->bytes = std::move(b);
  x->view = mf::ParseAct(x->bytes.data(), x->bytes.size());
  return x.release();
}
// The outputs that the caller did not ask for but the product needs, and the
// copies into the caller's buffers.
struct Sink {
  size_t M, N;
  const mf_output* y;
  std::vector<uint16_t> codes;
  std::vector<uint8_t> scales;
  std::vector<mf::i128> exact;
  Sink(size_t M_, size_t N_, const mf_output* y_) : M(M_), N(N_), y(y_) {}
  [[nodiscard]] bool A() const { return y->format == MF_OUT_MF16A; }
  [[nodiscard]] size_t Ncodes() const {
    return A() ? N * mf::Mf16aYstride(M) : M * N;
  }
  void Finish() {
    if (y->codes) std::memcpy(y->codes, codes.data(), codes.size() * 2);
    if (y->scales && A()) std::memcpy(y->scales, scales.data(), scales.size());
    if (y->exact_hi || y->exact_lo)
      for (size_t i = 0; i < exact.size(); ++i) {
        if (y->exact_hi) y->exact_hi[i] = int64_t(exact[i] >> 64);
        if (y->exact_lo) y->exact_lo[i] = uint64_t(exact[i]);
      }
    if (y->values) {
      const size_t ys = mf::Mf16aYstride(M), ss = mf::Mf16aSstride(M);
      for (size_t n = 0; n < N; ++n)
        for (size_t m = 0; m < M; ++m)
          y->values[n * M + m] =
              A() ? mf::Mf16aValue(codes[n * ys + m], scales[n * ss + m / 32],
                                   y->ko)
                  : mf::Mf16Value(codes[m * N + n], y->ko);
    }
  }
};
// ---------------------------------------------------------------- the element
// types of the caller: float32, float16, bfloat16
using mf::detail::Bf16ToFloat;
using mf::detail::HalfToFloat;
using mf::detail::StoreValues;
void CheckDtype(mf_dtype t) {
  if (t != MF_F32 && t != MF_F16 && t != MF_BF16)
    throw std::invalid_argument(
        "the element type is MF_F32, MF_F16 or MF_BF16");
}
void CheckKo(int ko, bool allow_auto = true) {
  if (allow_auto && ko == MF_AUTO) return;
  if (ko < -32768 || ko > 32767)
    throw std::invalid_argument("the output exponent ko is a 16-bit integer");
}
// The values of a buffer of `type` as doubles (exact), and the values of floats
// stored into a buffer of `type`.
std::vector<double> ValuesAsDoubles(const void* p, mf_dtype type, size_t n) {
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = type == MF_F32 ? double(static_cast<const float*>(p)[i])
           : type == MF_F16
               ? double(HalfToFloat(static_cast<const uint16_t*>(p)[i]))
               : double(Bf16ToFloat(static_cast<const uint16_t*>(p)[i]));
  }
  return v;
}
// ---------------------------------------------------------------- MF-A tensors
// in memory Throws unless `x` is an MF-A tensor; `whole_blocks`: its rows are
// whole blocks of 32 (the operands of a product and the tensors to encode), not
// the partial last block of an output.
void CheckRefShape(const mf_acts_ref* x, const char* what,
                   bool whole_blocks = true) {
  Need(x, what);
  if (x->codes == nullptr || x->scales == nullptr || x->rows == 0 ||
      x->cols == 0 || (whole_blocks && x->cols % 32 != 0) ||
      (x->width != 8 && x->width != 16) || x->cols > mf::kMaxCols)
    throw std::invalid_argument(
        std::string(what) +
        ": an MF-A tensor of rows x cols values (cols % 32 == 0 for an "
        "operand, width 8 or 16) with its codes and scale bytes is needed");
}
void CheckKx(int kx, const char* what) {
  if (kx < -32768 || kx > 32767)
    throw std::invalid_argument(std::string(what) +
                                ": the exponent kx is a 16-bit integer");
}
void CheckRef(const mf_acts_ref* x, const char* what,
              bool whole_blocks = true) {
  CheckRefShape(x, what, whole_blocks);
  CheckKx(x->kx, what);
}
// The view of an MF-A tensor in host memory.
mf::ActView HostView(const mf_acts_ref& x) {
  mf::ActView v;
  v.w = x.width;
  v.kx = x.kx;
  v.rows = x.rows;
  v.cols = x.cols;
  v.codes = static_cast<const uint8_t*>(x.codes);
  v.stride = mf::Align16(x.cols * size_t(x.width / 8));
  v.scale = x.scales;
  v.sstride = mf::Align16((x.cols + 31) / 32);
  return v;
}
bool OnCuda(const mf_options* o) {
  return o != nullptr && o->device == MF_DEVICE_CUDA;
}
void CheckDeviceOption(const mf_options* o) {
  if (o != nullptr && o->device != MF_DEVICE_CPU && o->device != MF_DEVICE_CUDA)
    throw std::invalid_argument(
        "the device is MF_DEVICE_CPU or MF_DEVICE_CUDA");
}
#if !MF_BUILT_CUDA
[[noreturn]] void NoCuda() {
  throw mf::NotBuiltError("this build of the library has no CUDA kernels");
}
#endif
#if MF_BUILT_CUDA
// The caller's current device is set back when the call ends (PyTorch keeps its
// own).
struct DeviceGuard {
  int previous = 0;
  explicit DeviceGuard(const mf_options& o) {
    MF_CUDA_CHECK(cudaGetDevice(&previous));
    MF_CUDA_CHECK(cudaSetDevice(o.cuda_device));
  }
  ~DeviceGuard() { cudaSetDevice(previous); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
};
mf::cuda::ActRef DeviceRef(const mf_acts_ref& x) {
  return mf::cuda::ActRef{x.codes, x.scales, x.rows, x.cols, x.width, x.kx};
}
cudaStream_t StreamOf(const mf_options& o) {
  return static_cast<cudaStream_t>(o.stream);
}
mf::cuda::Dtype DeviceDtype(mf_dtype t) {
  return t == MF_F32   ? mf::cuda::Dtype::kF32
         : t == MF_F16 ? mf::cuda::Dtype::kF16
                       : mf::cuda::Dtype::kBf16;
}
const mf::cuda::DeviceWeights& DeviceCopy(const mf_weights* w, int device) {
  mf_weights* m = const_cast<mf_weights*>(w);
  const std::lock_guard<std::mutex> lock(m->m);
  auto& p = m->dev[device];
  if (!p) p = std::make_unique<mf::cuda::DeviceWeights>(w->view);
  return *p;
}
#endif
}  // namespace

namespace {
// The options of the encoder for a layout and a profile of the C interface; the
// steps are the table of profile Q (null: fitted by the encoder) and are
// ignored for profile U.
mf::BsmfOptions EncoderOptions(mf_layout layout, mf_profile profile,
                               const uint8_t* steps) {
  if (layout != MF_LAYOUT_LANE && layout != MF_LAYOUT_DWORD)
    throw std::invalid_argument("layout: MF_LAYOUT_LANE or MF_LAYOUT_DWORD");
  if (profile != MF_PROFILE_U && profile != MF_PROFILE_Q)
    throw std::invalid_argument("profile: MF_PROFILE_U or MF_PROFILE_Q");
  mf::BsmfOptions options;
  options.layout =
      layout == MF_LAYOUT_DWORD ? mf::Layout::kDword : mf::Layout::kLane;
  options.profile = profile == MF_PROFILE_Q ? mf::Profile::kQ : mf::Profile::kU;
  options.steps = profile == MF_PROFILE_Q ? steps : nullptr;
  return options;
}
// The MF16-A result of a function as the reference writes it.
mf::Out OutOf(const mf_acts_ref& y) {
  mf::Out o;
  o.code = static_cast<uint16_t*>(y.codes);
  o.scale = y.scales;
  o.ystride = mf::Mf16aYstride(y.cols);
  o.sstride = mf::Mf16aSstride(y.cols);
  return o;
}
}  // namespace

extern "C" {
const char* mf_version(void) { return MF_VERSION_STRING; }
const char* mf_last_error(void) { return LastError().c_str(); }
int mf_has_cuda(void) {
#if MF_BUILT_CUDA
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  for (int d = 0; d < n; ++d) {
    int ma = 0, mi = 0;
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d);
    if (ma * 10 + mi >= 61) return 1;
  }
#endif
  return 0;
}
mf_status mf_cuda_trim_cache(int cuda_device) {
  return Guard([&] {
#if MF_BUILT_CUDA
    const DeviceGuard device(
        {MF_DEVICE_CUDA, MF_KERNEL_AUTO, cuda_device, nullptr});
    mf::cuda::TrimWorkspace();
#else
    (void)cuda_device;
    NoCuda();
#endif
  });
}

mf_status mf_weights_encode_f32(const float* w, size_t rows, size_t cols,
                                int width, int block, mf_layout layout,
                                mf_profile profile, const uint8_t* steps,
                                mf_weights** out) {
  return Guard([&] {
    Need(w, "w");
    Need(out, "out");
    *out = MakeWeights(mf::EncodeBsmf(w, rows, cols, width, block,
                                      EncoderOptions(layout, profile, steps)));
  });
}
mf_status mf_weights_encode_f64(const double* w, size_t rows, size_t cols,
                                int width, int block, mf_layout layout,
                                mf_profile profile, const uint8_t* steps,
                                mf_weights** out) {
  return Guard([&] {
    Need(w, "w");
    Need(out, "out");
    *out = MakeWeights(mf::EncodeBsmf(w, rows, cols, width, block,
                                      EncoderOptions(layout, profile, steps)));
  });
}
mf_status mf_weights_load(const void* bytes, size_t size, mf_weights** out) {
  return Guard(
      [&] {
        Need(bytes, "bytes");
        Need(out, "out");
        const uint8_t* p = static_cast<const uint8_t*>(bytes);
        *out = MakeWeights(std::vector<uint8_t>(p, p + size));
      },
      MF_ERROR_FORMAT);
}
const void* mf_weights_bytes(const mf_weights* w, size_t* size) {
  if (!w) return nullptr;
  if (size) *size = w->bytes.size();
  return w->bytes.data();
}
mf_status mf_weights_get_info(const mf_weights* w, mf_weights_info* info) {
  return Guard([&] {
    Need(w, "w");
    Need(info, "info");
    const mf::BsmfView& v = w->view;
    *info = mf_weights_info{
        v.w,
        v.b,
        v.q,
        v.rows,
        v.cols,
        v.t,
        int(v.layout == mf::Layout::kDword ? MF_LAYOUT_DWORD : MF_LAYOUT_LANE),
        int(v.profile == mf::Profile::kQ ? MF_PROFILE_Q : MF_PROFILE_U)};
  });
}
mf_status mf_weights_decode(const mf_weights* w, float* out) {
  return Guard([&] {
    Need(w, "w");
    Need(out, "out");
    mf::DecodeBsmf(w->view, out);
  });
}
void mf_weights_free(mf_weights* w) { std::unique_ptr<mf_weights>(w).reset(); }

mf_status mf_acts_encode_f32(const float* x, size_t rows, size_t cols,
                             mf_acts_format format, mf_acts** out) {
  return Guard([&] {
    Need(x, "x");
    Need(out, "out");
    if (format != MF_ACTS_MF8A && format != MF_ACTS_MF16A)
      throw std::invalid_argument(
          "mf_acts_encode: the format is MF_ACTS_MF8A or MF_ACTS_MF16A");
    *out = MakeActs(format == MF_ACTS_MF8A ? mf::EncodeMf8a(x, rows, cols)
                                           : mf::EncodeMf16a(x, rows, cols));
  });
}
mf_status mf_acts_encode_f64(const double* x, size_t rows, size_t cols,
                             mf_acts_format format, mf_acts** out) {
  return Guard([&] {
    Need(x, "x");
    Need(out, "out");
    if (format != MF_ACTS_MF8A && format != MF_ACTS_MF16A)
      throw std::invalid_argument(
          "mf_acts_encode: the format is MF_ACTS_MF8A or MF_ACTS_MF16A");
    *out = MakeActs(format == MF_ACTS_MF8A ? mf::EncodeMf8a(x, rows, cols)
                                           : mf::EncodeMf16a(x, rows, cols));
  });
}
mf_status mf_acts_encode_mf8a_f32(const float* x, size_t rows, size_t cols,
                                  int kx, mf_acts** out) {
  return Guard([&] {
    Need(x, "x");
    Need(out, "out");
    *out = MakeActs(mf::EncodeMf8a(x, rows, cols, kx));
  });
}
mf_status mf_acts_encode_mf16a_f32(const float* x, size_t rows, size_t cols,
                                   int kx, mf_acts** out) {
  return Guard([&] {
    Need(x, "x");
    Need(out, "out");
    *out = MakeActs(mf::EncodeMf16a(x, rows, cols, kx));
  });
}
mf_status mf_acts_load(const void* bytes, size_t size, mf_acts** out) {
  return Guard(
      [&] {
        Need(bytes, "bytes");
        Need(out, "out");
        const uint8_t* p = static_cast<const uint8_t*>(bytes);
        *out = MakeActs(std::vector<uint8_t>(p, p + size));
      },
      MF_ERROR_FORMAT);
}
const void* mf_acts_bytes(const mf_acts* x, size_t* size) {
  if (!x) return nullptr;
  if (size) *size = x->bytes.size();
  return x->bytes.data();
}
mf_status mf_acts_get_info(const mf_acts* x, mf_acts_info* info) {
  return Guard([&] {
    Need(x, "x");
    Need(info, "info");
    *info = mf_acts_info{x->view.rows, x->view.cols, x->view.kx, x->view.w};
  });
}
mf_status mf_acts_decode(const mf_acts* x, float* out) {
  return Guard([&] {
    Need(x, "x");
    Need(out, "out");
    mf::DecodeActs(x->view, out);
  });
}
void mf_acts_free(mf_acts* x) { std::unique_ptr<mf_acts>(x).reset(); }

mf_status mf_gemm(const mf_weights* w, const mf_acts* x, const mf_output* y,
                  const mf_options* options) {
  return Guard([&] {
    Need(w, "w");
    Need(x, "x");
    Need(y, "y");
    if (y->format != MF_OUT_MF16 && y->format != MF_OUT_MF16A)
      throw std::invalid_argument(
          "mf_gemm: the output format is MF_OUT_MF16 or MF_OUT_MF16A");
    CheckKo(y->ko, false);
    const mf_options opt =
        options ? *options
                : mf_options{MF_DEVICE_CPU, MF_KERNEL_AUTO, 0, nullptr};
    const mf::BsmfView& A = w->view;
    const mf::ActView& X = x->view;
    if (A.cols != X.cols)
      throw std::invalid_argument("mf_gemm: the operands differ in cols");
    Sink s(A.rows, X.rows, y);
    const bool want_exact = y->exact_hi || y->exact_lo;
    if (opt.device == MF_DEVICE_CPU) {
      s.codes.resize(s.Ncodes());
      if (s.A()) s.scales.resize(X.rows * mf::Mf16aSstride(A.rows));
      if (want_exact) s.exact.resize(A.rows * X.rows);
      mf::Out o;
      o.code = s.codes.data();
      o.exact = want_exact ? s.exact.data() : nullptr;
      if (s.A()) {
        o.scale = s.scales.data();
        o.ystride = mf::Mf16aYstride(A.rows);
        o.sstride = mf::Mf16aSstride(A.rows);
      }
      mf::Mf16Scales(A.t, X.Exponent(), y->ko, o.mt, o.E);
      if (opt.kernel == MF_KERNEL_REFERENCE)
        mf::GemmReference(A, X, o);
      else
        mf::Gemm(A, X, o);
    } else if (opt.device == MF_DEVICE_CUDA) {
      if (opt.kernel == MF_KERNEL_REFERENCE)
        throw std::invalid_argument(
            "mf_gemm: the reference kernel runs on the CPU");
#if MF_BUILT_CUDA
      struct DeviceGuard {  // the caller's current device is set back (PyTorch
                            // keeps its own)
        int prev = 0;
        explicit DeviceGuard(int d) {
          MF_CUDA_CHECK(cudaGetDevice(&prev));
          MF_CUDA_CHECK(cudaSetDevice(d));
        }
        ~DeviceGuard() { cudaSetDevice(prev); }
      } guard_device(opt.cuda_device);
      mf_weights* wm = const_cast<mf_weights*>(w);
      const mf::cuda::DeviceWeights* dw;
      {
        std::lock_guard<std::mutex> lock(wm->m);
        auto& p = wm->dev[opt.cuda_device];
        if (!p) p = std::make_unique<mf::cuda::DeviceWeights>(A);
        dw = p.get();
      }
      const mf::cuda::DeviceActs dx(X);
      mf::cuda::DeviceResult dy(
          *dw, dx, s.A() ? mf::Output::kMf16a : mf::Output::kMf16, want_exact);
      mf::cuda::Gemm(*dw, dx, y->ko, dy);
      MF_CUDA_CHECK(cudaDeviceSynchronize());
      if (s.A()) {
        mf::Mf16aResult r = mf::cuda::DownloadMf16a(dy);
        s.codes = std::move(r.codes);
        s.scales = std::move(r.scales);
      } else
        s.codes = mf::cuda::DownloadMf16(dy).codes;
      if (want_exact) s.exact = mf::cuda::DownloadExact(dy);
#else
      throw mf::NotBuiltError(
          "mf_gemm: this build of the library has no CUDA kernels");
#endif
    } else
      throw std::invalid_argument(
          "mf_gemm: the device is MF_DEVICE_CPU or MF_DEVICE_CUDA");
    s.Finish();
  });
}
int mf_suggest_ko(const mf_weights* w, const mf_acts* x,
                  mf_output_format format) {
  if (!w || !x) return 0;
  try {
    return mf::SuggestKo(
        w->view, x->view,
        format == MF_OUT_MF16A ? mf::Output::kMf16a : mf::Output::kMf16);
  } catch (...) {
    return 0;
  }
}

size_t mf_acts_code_stride(size_t cols, int width) {
  return mf::Align16(cols * size_t(width / 8));
}
size_t mf_acts_scale_stride(size_t cols) {
  return mf::Align16((cols + 31) / 32);
}

namespace {
// The exponent kx of the values of a buffer, on the device of the options or on
// the host.
int FindKx(const void* x, mf_dtype type, size_t rows, size_t cols, int width,
           const mf_options* options) {
  Need(x, "x");
  CheckDtype(type);
  CheckDeviceOption(options);
  if (rows == 0 || cols == 0 || cols % 32 != 0 || (width != 8 && width != 16))
    throw std::invalid_argument(
        "rows x cols values with cols % 32 == 0, width 8 or 16");
  if (OnCuda(options)) {
#if MF_BUILT_CUDA
    const DeviceGuard device(*options);
    return mf::cuda::FindExponent(x, DeviceDtype(type), rows, cols, width,
                                  StreamOf(*options));
#else
    NoCuda();
#endif
  }
  const std::vector<double> v = ValuesAsDoubles(x, type, rows * cols);
  const std::vector<uint8_t> d = width == 8
                                     ? mf::EncodeMf8a(v.data(), rows, cols)
                                     : mf::EncodeMf16a(v.data(), rows, cols);
  int16_t kx;
  std::memcpy(&kx, d.data() + 6, 2);
  return kx;
}
}  // namespace
mf_status mf_acts_find_exponent(const void* x, mf_dtype type, size_t rows,
                                size_t cols, int width,
                                const mf_options* options, int* kx) {
  return Guard([&] {
    Need(kx, "kx");
    *kx = FindKx(x, type, rows, cols, width, options);
  });
}
mf_status mf_acts_from_values(const void* x, mf_dtype type, mf_acts_ref* y,
                              const mf_options* options) {
  return Guard([&] {
    Need(x, "x");
    CheckRefShape(y, "mf_acts_from_values");
    CheckDtype(type);
    CheckDeviceOption(options);
    if (y->kx == MF_AUTO)
      y->kx = FindKx(x, type, y->rows, y->cols, y->width, options);
    CheckKx(y->kx, "mf_acts_from_values");
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      const DeviceGuard device(*options);
      mf::cuda::CastToActs(x, DeviceDtype(type), DeviceRef(*y),
                           StreamOf(*options));
      return;
#else
      NoCuda();
#endif
    }
    const std::vector<double> v = ValuesAsDoubles(x, type, y->rows * y->cols);
    const std::vector<uint8_t> d =
        y->width == 8 ? mf::EncodeMf8a(v.data(), y->rows, y->cols, y->kx)
                      : mf::EncodeMf16a(v.data(), y->rows, y->cols, y->kx);
    const mf::ActView e = mf::ParseAct(d.data(), d.size());
    std::memcpy(y->codes, e.codes, e.rows * e.stride);
    std::memcpy(y->scales, e.scale, e.rows * e.sstride);
  });
}
mf_status mf_acts_to_values(const mf_acts_ref* x, mf_dtype type, void* out,
                            const mf_options* options) {
  return Guard([&] {
    CheckRef(x, "mf_acts_to_values", false);
    Need(out, "out");
    CheckDtype(type);
    CheckDeviceOption(options);
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      const DeviceGuard device(*options);
      mf::cuda::CastActs(DeviceRef(*x), DeviceDtype(type), out,
                         StreamOf(*options));
      return;
#else
      NoCuda();
#endif
    }
    std::vector<float> f(x->rows * x->cols);
    mf::DecodeActs(HostView(*x), f.data());
    StoreValues(f.data(), f.size(), type, out);
  });
}
mf_status mf_weights_to_values(const mf_weights* w, mf_dtype type, void* out,
                               const mf_options* options) {
  return Guard([&] {
    Need(w, "w");
    Need(out, "out");
    CheckDtype(type);
    CheckDeviceOption(options);
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      const DeviceGuard device(*options);
      mf::cuda::CastWeights(DeviceCopy(w, options->cuda_device),
                            DeviceDtype(type), out, StreamOf(*options));
      return;
#else
      NoCuda();
#endif
    }
    std::vector<float> f(w->view.rows * w->view.cols);
    mf::DecodeBsmf(w->view, f.data());
    StoreValues(f.data(), f.size(), type, out);
  });
}
mf_status mf_linear(const mf_weights* w, const mf_acts_ref* x, mf_acts_ref* y,
                    int ko, const mf_options* options) {
  return Guard([&] {
    Need(w, "w");
    CheckRef(x, "mf_linear");
    Need(y, "y");
    CheckKo(ko);
    CheckDeviceOption(options);
    const mf::BsmfView& A = w->view;
    if (x->cols != A.cols)
      throw std::invalid_argument("mf_linear: the operands differ in cols");
    if (y->codes == nullptr || y->scales == nullptr || y->width != 16 ||
        y->rows != x->rows || y->cols != A.rows)
      throw std::invalid_argument(
          "mf_linear: y is MF16-A of x rows x w rows values, with its codes "
          "and scale bytes");
    if (ko == MF_AUTO) {
      std::call_once(w->bound_once, [&] { w->bound = mf::WeightBound(A); });
      double l1 = 0;
      if (OnCuda(options)) {
#if MF_BUILT_CUDA
        const DeviceGuard device(*options);
        l1 = mf::cuda::ActivationL1(DeviceRef(*x), StreamOf(*options));
#else
        NoCuda();
#endif
      } else {
        l1 = mf::ActivationL1(HostView(*x));
      }
      ko = mf::SuggestKo(w->bound, A.t, l1, x->width == 16 ? x->kx - 11 : x->kx,
                         mf::Output::kMf16a);
    }
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      if (options->kernel == MF_KERNEL_REFERENCE)
        throw std::invalid_argument(
            "mf_linear: the reference kernel runs on the CPU");
      const DeviceGuard device(*options);
      mf::cuda::ActRef out = DeviceRef(*y);
      mf::cuda::Linear(DeviceCopy(w, options->cuda_device), DeviceRef(*x), out,
                       ko, StreamOf(*options));
      y->kx = ko;
      return;
#else
      NoCuda();
#endif
    }
    const mf::ActView X = HostView(*x);
    mf::Out o;
    o.code = static_cast<uint16_t*>(y->codes);
    o.scale = y->scales;
    o.ystride = mf::Mf16aYstride(A.rows);
    o.sstride = mf::Mf16aSstride(A.rows);
    mf::Mf16Scales(A.t, X.Exponent(), ko, o.mt, o.E);
    if (options != nullptr && options->kernel == MF_KERNEL_REFERENCE)
      mf::GemmReference(A, X, o);
    else
      mf::Gemm(A, X, o);
    y->kx = ko;
  });
}

namespace {
// Returns e such that every value of the tensor is below 2^e (INT_MIN for
// zeros): the order of magnitude of its largest element.
int PeakExponent(const mf_acts_ref& x, const mf_options* options) {
  if (OnCuda(options)) {
#if MF_BUILT_CUDA
    const DeviceGuard device(*options);
    return mf::cuda::PeakExponent(DeviceRef(x), StreamOf(*options));
#else
    NoCuda();
#endif
  }
  const mf::ActView v = HostView(x);
  int peak = INT_MIN;
  for (size_t n = 0; n < v.rows; ++n)
    for (size_t m = 0; m < v.cols; ++m) {
      const mf::reference::ElementValue e = mf::reference::ElementOf(v, n, m);
      if (e.integer != 0)
        peak =
            std::max(peak, 64 -
                               __builtin_clzll(static_cast<unsigned long long>(
                                   std::llabs(e.integer))) +
                               e.x);
    }
  return peak == INT_MIN
             ? peak
             : peak + v.Exponent() -
                   5;  // the exponent of the values is kx - h = exponent() - 5
}
// The output scale 2^ko under which no result of a + b or a b saturates, from
// the orders of magnitude of the operands: the sum is below 2^(max + 1), the
// product below 2^(sum of the two); the largest MF16-A output is 360945 2^ko
// (above 2^(ko + 18)).
int FittingOutputScale(const mf_acts_ref& a, const mf_acts_ref& b,
                       bool multiply, const mf_options* options) {
  const long long pa = PeakExponent(a, options), pb = PeakExponent(b, options);
  if (pa == INT_MIN && pb == INT_MIN) return 0;
  const long long bound =
      multiply ? (pa == INT_MIN || pb == INT_MIN ? INT_MIN : pa + pb)
               : std::max(pa, pb) + 1;
  return bound == INT_MIN
             ? 0
             : int(std::max<long long>(-32768,
                                       std::min<long long>(32767, bound - 18)));
}
// The sum or the product of two MF-A tensors, on the host or on the device.
void BinaryOp(const mf_acts_ref* a, const mf_acts_ref* b, mf_acts_ref* y,
              int ko, const mf_options* options, bool multiply) {
  const char* who = multiply ? "mf_mul" : "mf_add";
  CheckRef(a, who);
  CheckRef(b, who);
  Need(y, "y");
  CheckKo(ko);
  CheckDeviceOption(options);
  if (a->rows != b->rows || a->cols != b->cols || y->rows != a->rows ||
      y->cols != a->cols || y->width != 16 || y->codes == nullptr ||
      y->scales == nullptr)
    throw std::invalid_argument(
        std::string(who) +
        ": the operands and the MF16-A result have the same rows x cols");
  if (ko == MF_AUTO) ko = FittingOutputScale(*a, *b, multiply, options);
  if (OnCuda(options)) {
#if MF_BUILT_CUDA
    const DeviceGuard device(*options);
    mf::cuda::ActRef out = DeviceRef(*y);
    if (multiply)
      mf::cuda::Multiply(DeviceRef(*a), DeviceRef(*b), out, ko,
                         StreamOf(*options));
    else
      mf::cuda::Add(DeviceRef(*a), DeviceRef(*b), out, ko, StreamOf(*options));
    y->kx = ko;
    return;
#else
    NoCuda();
#endif
  }
  mf::Out o;
  o.code = static_cast<uint16_t*>(y->codes);
  o.scale = y->scales;
  o.ystride = mf::Mf16aYstride(a->cols);
  o.sstride = mf::Mf16aSstride(a->cols);
  if (multiply)
    mf::Mul(HostView(*a), HostView(*b), ko, o);
  else
    mf::Add(HostView(*a), HostView(*b), ko, o);
  y->kx = ko;
}
}  // namespace
mf_status mf_add(const mf_acts_ref* a, const mf_acts_ref* b, mf_acts_ref* y,
                 int ko, const mf_options* options) {
  return Guard([&] { BinaryOp(a, b, y, ko, options, false); });
}
mf_status mf_mul(const mf_acts_ref* a, const mf_acts_ref* b, mf_acts_ref* y,
                 int ko, const mf_options* options) {
  return Guard([&] { BinaryOp(a, b, y, ko, options, true); });
}

namespace {
// Throws unless y is an MF16-A tensor of the shape of x.
void CheckResult(const mf_acts_ref& x, const mf_acts_ref* y, const char* who) {
  Need(y, "y");
  if (y->rows != x.rows || y->cols != x.cols || y->width != 16 ||
      y->codes == nullptr || y->scales == nullptr)
    throw std::invalid_argument(
        std::string(who) +
        ": y is MF16-A of the shape of x, with its codes and scale bytes");
}
// A function of one tensor x, or of x and x2, on the host or on the device.
void FunctionOp(mf::Function f, const char* who, const mf_acts_ref* x,
                const mf_acts_ref* x2, mf_acts_ref* y, int ko, unsigned* flags,
                const mf_options* options) {
  CheckRef(x, who);
  if (mf::TakesSecond(f)) {
    CheckRef(x2, who);
    if (x2->rows != x->rows || x2->cols != x->cols)
      throw std::invalid_argument(std::string(who) +
                                  ": the operands have the same rows x cols");
  }
  CheckResult(*x, y, who);
  CheckKo(ko);
  CheckDeviceOption(options);
  if (OnCuda(options)) {
#if MF_BUILT_CUDA
    const DeviceGuard device(*options);
    mf::cuda::ActRef out = DeviceRef(*y);
    mf::cuda::Apply(f, DeviceRef(*x),
                    mf::TakesSecond(f) ? DeviceRef(*x2) : mf::cuda::ActRef{},
                    out, ko, flags, StreamOf(*options));
    y->kx = out.kx;
    return;
#else
    NoCuda();
#endif
  }
  const mf::ActView X = HostView(*x);
  int scale = 0;
  const unsigned got = mf::Apply(f, X, mf::TakesSecond(f) ? HostView(*x2) : X,
                                 ko, OutOf(*y), &scale);
  y->kx = scale;
  if (flags != nullptr) *flags = got;
}
}  // namespace

#define MF_FUNCTION_(name, FN)                                                \
  mf_status name(const mf_acts_ref* x, mf_acts_ref* y, int ko,                \
                 unsigned* flags, const mf_options* options) {                \
    return Guard([&] {                                                        \
      FunctionOp(mf::Function::FN, #name, x, nullptr, y, ko, flags, options); \
    });                                                                       \
  }
#define MF_FUNCTION2_(name, FN)                                               \
  mf_status name(const mf_acts_ref* x, const mf_acts_ref* x2, mf_acts_ref* y, \
                 int ko, unsigned* flags, const mf_options* options) {        \
    return Guard([&] {                                                        \
      FunctionOp(mf::Function::FN, #name, x, x2, y, ko, flags, options);      \
    });                                                                       \
  }
MF_FUNCTION_(mf_sigmoid, kSigmoid)
MF_FUNCTION_(mf_tanh, kTanh)
MF_FUNCTION_(mf_gelu, kGelu)
MF_FUNCTION_(mf_exp2, kExp2)
MF_FUNCTION_(mf_exp, kExp)
MF_FUNCTION_(mf_log2, kLog2)
MF_FUNCTION_(mf_sqrt, kSqrt)
MF_FUNCTION_(mf_rsqrt, kRsqrt)
MF_FUNCTION_(mf_silu, kSilu)
MF_FUNCTION_(mf_softmax, kSoftmax)
MF_FUNCTION2_(mf_pow, kPow)
MF_FUNCTION2_(mf_div, kDivide)
MF_FUNCTION2_(mf_swiglu, kSwiGlu)
#undef MF_FUNCTION_
#undef MF_FUNCTION2_

mf_status mf_rmsnorm(const mf_acts_ref* x, const mf_acts_ref* gain,
                     uint32_t eps_mantissa, int eps_exponent, mf_acts_ref* y,
                     int ko, unsigned* flags, const mf_options* options) {
  return Guard([&] {
    CheckRef(x, "mf_rmsnorm");
    CheckRef(gain, "mf_rmsnorm");
    CheckResult(*x, y, "mf_rmsnorm");
    CheckKo(ko);
    CheckDeviceOption(options);
    if (gain->rows != 1 || gain->cols != x->cols || eps_mantissa == 0)
      throw std::invalid_argument(
          "mf_rmsnorm: the gain is one row of the columns of x, eps is"
          " positive");
    if (flags != nullptr) *flags = 0;
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      const DeviceGuard device(*options);
      mf::cuda::ActRef out = DeviceRef(*y);
      mf::cuda::RmsNorm(DeviceRef(*x), DeviceRef(*gain), eps_mantissa,
                        eps_exponent, out, ko, StreamOf(*options));
      y->kx = out.kx;
      return;
#else
      NoCuda();
#endif
    }
    int scale = 0;
    mf::RmsNorm(HostView(*x), HostView(*gain), eps_mantissa, eps_exponent, ko,
                OutOf(*y), &scale);
    y->kx = scale;
  });
}

mf_status mf_tensor_from_values(const void* values, mf_dtype type, size_t rows,
                                size_t cols, mf_format format, int scale,
                                int block, mf_tensor** out) {
  return Guard([&] {
    mf::detail::TensorFromValues(values, type, rows, cols, format, scale, block,
                                 out);
  });
}
mf_status mf_tensor_get_info(const mf_tensor* t, mf_tensor_info* info) {
  return Guard([&] { mf::detail::TensorGetInfo(t, info); });
}
mf_status mf_tensor_to_values(const mf_tensor* t, mf_dtype type, void* out) {
  return Guard([&] { mf::detail::TensorToValues(t, type, out); });
}
mf_status mf_tensor_requantize(const mf_tensor* t, mf_format format, int scale,
                               mf_tensor** out) {
  return Guard([&] { mf::detail::TensorRequantize(t, format, scale, out); });
}
mf_status mf_tensor_gemm(const mf_tensor* a, const mf_tensor* b,
                         const mf_tensor* c,
                         const mf_tensor_gemm_options* gemm_options,
                         const mf_options* options, mf_tensor** out) {
  return Guard([&] {
    CheckDeviceOption(options);
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      if (options->kernel == MF_KERNEL_REFERENCE)
        throw std::invalid_argument(
            "mf_tensor_gemm: the reference kernel runs on the CPU");
      const DeviceGuard device(*options);
      mf::detail::TensorGemmCuda(a, b, c, gemm_options, options->cuda_device,
                                 StreamOf(*options), out);
      return;
#else
      NoCuda();
#endif
    }
    mf::detail::TensorGemm(a, b, c, gemm_options, out);
  });
}
mf_status mf_tensor_gemm_acts(const mf_tensor* a, const mf_tensor* b,
                              mf_acts_ref* y, int ko,
                              const mf_options* options) {
  return Guard([&] {
    CheckDeviceOption(options);
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      if (options->kernel == MF_KERNEL_REFERENCE)
        throw std::invalid_argument(
            "mf_tensor_gemm_acts: the reference kernel runs on the CPU");
      const DeviceGuard device(*options);
      mf::detail::TensorGemmActsCuda(a, b, y, ko, options->cuda_device,
                                     StreamOf(*options));
      return;
#else
      NoCuda();
#endif
    }
    mf::detail::TensorGemmActs(a, b, y, ko);
  });
}
mf_status mf_tensor_linear(const mf_tensor* w, const mf_acts_ref* x,
                           mf_acts_ref* y, int ko, const mf_options* options) {
  return Guard([&] {
    Need(w, "w");
    CheckRefShape(x, "mf_tensor_linear");
    Need(y, "y");
    CheckDeviceOption(options);
    if (ko != MF_AUTO && (ko < -4096 || ko > 4096))
      throw std::invalid_argument("mf_tensor_linear: ko is -4096 .. 4096");
    const mf::MfwView* weights = mf::detail::TensorMfw(
        w, OnCuda(options) ? mf::Layout::kLane : mf::Layout::kDword);
    if (weights == nullptr && OnCuda(options)) {
      throw mf::NotBuiltError(
          "mf_tensor_linear: the tensors with blocks run on the CPU");
    }
    CheckKx(x->kx, "mf_tensor_linear");
    if (weights == nullptr) {
      mf::detail::TensorLinear(w, x, y, ko, options);
      return;
    }
    if (x->cols != weights->cols)
      throw std::invalid_argument(
          "mf_tensor_linear: the operands differ in cols");
    if (y->codes == nullptr || y->scales == nullptr || y->width != 16 ||
        y->rows != x->rows || y->cols != weights->rows)
      throw std::invalid_argument(
          "mf_tensor_linear: y is MF16-A of x rows x w rows values, with its "
          "codes and scale bytes");
    if (OnCuda(options)) {
#if MF_BUILT_CUDA
      const DeviceGuard device(*options);
      const mf::cuda::ActRef operand = DeviceRef(*x);
      if (ko == MF_AUTO) {
        ko = mf::SuggestKo(
            *weights, mf::cuda::ActivationL1(operand, StreamOf(*options)),
            x->width == 16 ? x->kx - 11 : x->kx, mf::Output::kMf16a);
      }
      mf::cuda::ActRef result = DeviceRef(*y);
      mf::cuda::LinearMfw(mf::detail::TensorDevice(w, options->cuda_device),
                          operand, result, ko, StreamOf(*options));
      y->kx = ko;
      return;
#else
      NoCuda();
#endif
    }
    const mf::ActView acts = HostView(*x);
    if (ko == MF_AUTO) ko = mf::SuggestKo(*weights, acts, mf::Output::kMf16a);
    mf::Out out;
    out.code = static_cast<uint16_t*>(y->codes);
    out.scale = y->scales;
    out.ystride = mf::Mf16aYstride(weights->rows);
    out.sstride = mf::Mf16aSstride(weights->rows);
    out.mt = 1;
    out.E = mf::MfwScales(weights->exponent, acts.Exponent(), ko);
    mf::GemmMfw(*weights, acts, out);
    y->kx = ko;
  });
}
void mf_tensor_free(mf_tensor* t) { mf::detail::TensorFree(t); }

size_t mf_mf16a_ystride(size_t M) { return mf::Mf16aYstride(M); }
size_t mf_mf16a_sstride(size_t M) { return mf::Mf16aSstride(M); }
mf_status mf_decode_mf16(const uint16_t* codes, size_t M, size_t N, int ko,
                         float* out) {
  return Guard([&] {
    Need(codes, "codes");
    Need(out, "out");
    for (size_t n = 0; n < N; ++n)
      for (size_t m = 0; m < M; ++m)
        out[n * M + m] = mf::Mf16Value(codes[m * N + n], ko);
  });
}
mf_status mf_decode_mf16a(const uint16_t* codes, const uint8_t* scales,
                          size_t M, size_t N, int ko, float* out) {
  return Guard([&] {
    Need(codes, "codes");
    Need(scales, "scales");
    Need(out, "out");
    const size_t ys = mf::Mf16aYstride(M), ss = mf::Mf16aSstride(M);
    for (size_t n = 0; n < N; ++n)
      for (size_t m = 0; m < M; ++m)
        out[n * M + m] =
            mf::Mf16aValue(codes[n * ys + m], scales[n * ss + m / 32], ko);
  });
}
uint16_t mf_round_mf16(int64_t hi, uint64_t lo, int E) {
  return mf::RoundMf16(mf::Join128(hi, lo), E);
}
uint16_t mf_round_mf16_div(int64_t hi, uint64_t lo, int E, uint32_t mu) {
  return mf::RoundMf16Div(mf::Join128(hi, lo), E, mu);
}
uint32_t mf_mf16a_scale_byte(uint64_t hi, uint64_t lo, int e3) {
  return mf::Mf16aNeed((mf::u128(hi) << 64) | mf::u128(lo), e3);
}
mf_status mf_mf16a_encode(const int64_t* hi, const uint64_t* lo, size_t M,
                          size_t N, int E, uint16_t* codes, uint8_t* scales) {
  return Guard([&] {
    Need(hi, "hi");
    Need(lo, "lo");
    Need(codes, "codes");
    Need(scales, "scales");
    std::vector<mf::i128> num(M * N);
    for (size_t i = 0; i < num.size(); ++i) num[i] = mf::Join128(hi[i], lo[i]);
    mf::Out o;
    o.code = codes;
    o.scale = scales;
    o.ystride = mf::Mf16aYstride(M);
    o.sstride = mf::Mf16aSstride(M);
    mf::Mf16aEncode(num.data(), M, N, E, o);
  });
}
void mf_output_scaling(float t, int kx, int ko, int64_t* mt, int* E) {
  int64_t m;
  int e;
  mf::Mf16Scales(t, kx, ko, m, e);
  if (mt) *mt = m;
  if (E) *E = e;
}
mf_status mf_rel_table(int q, int32_t* table) {
  return Guard([&] {
    Need(table, "table");
    if (q < mf::kQMin || q > mf::kQMax)
      throw std::invalid_argument("mf_rel_table: q = 1..32");
    mf::RelTable(q, table);
  });
}
}  // extern "C"
