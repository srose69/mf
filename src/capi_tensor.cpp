// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the MF tensors of the C interface (mf/mf.h) over the core library.
#include "src/capi_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "mf/base.hpp"
#include "mf/config.hpp"
#include "mf/core/gemm.hpp"
#include "mf/core/quant.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/formats/scale.hpp"
#include "mf/gemm.hpp"
#include "mf/out.hpp"
#include "src/capi_convert.hpp"
#if MF_BUILT_CUDA
#include "mf/cuda/core.hpp"
#include "mf/cuda/tensors.hpp"
#endif

// A tensor of the library, and the bytes the kernels read of it, made on first
// use for each layout of the elements (an unblocked tensor only).
struct mf_tensor {
  mf::core::Tensor tensor;
  mutable std::once_flag kernel_once[2];
  mutable std::vector<uint8_t> kernel_bytes[2];
  mutable mf::MfwView kernel_view[2];
#if MF_BUILT_CUDA
  std::mutex device_mutex;
  std::map<int, std::unique_ptr<mf::cuda::DeviceMfw>>
      device;  // The kernel copies on the devices it ran a linear product on.
  std::map<int, std::unique_ptr<mf::cuda::DeviceCoreTensor>>
      device_core;  // The copies of the tensor on the devices of a product.
#endif
};

namespace mf::detail {
namespace {

// Throws where this CPU cannot run the instructions this file is compiled for.
void RequireCpu() {
#if defined(__AVX2__) && defined(__FMA__)
  if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")))
    throw NotBuiltError("MF tensors need a CPU with AVX2 and FMA");
#endif
}

template <class T>
void Need(const T* p, const char* what) {
  if (p == nullptr) throw std::invalid_argument(std::string(what) + " is NULL");
}

core::Format ToFormat(mf_format format, bool allow_same) {
  if (format == MF_FORMAT_SAME && allow_same) return core::Format::kSame;
  if (format < MF_FORMAT_MF4Q || format > MF_FORMAT_MF16U)
    throw std::invalid_argument(
        "the format is one of MF_FORMAT_MF4Q .. MF_FORMAT_MF16U");
  return static_cast<core::Format>(format);
}

void CheckScale(int scale, bool allow_auto) {
  if (allow_auto && scale == core::kAutoScale) return;
  if (scale < core::kMinScale || scale > core::kMaxScale)
    throw std::invalid_argument("the scale is -160 .. 160");
}

void CheckType(mf_dtype type) {
  if (type != MF_F32 && type != MF_F16 && type != MF_BF16)
    throw std::invalid_argument(
        "the element type is MF_F32, MF_F16 or MF_BF16");
}

core::Source SourceOf(mf_dtype type) {
  return type == MF_F32   ? core::Source::kFP32
         : type == MF_F16 ? core::Source::kFP16
                          : core::Source::kBF16;
}

// Returns the MFW bytes (mfw.hpp) of an unblocked tensor in `layout`: the codes
// as they are, the profile of the format, the steps of its lattice, the
// exponent of the tensor and of the h of the format together.
std::vector<uint8_t> KernelBytes(const core::Tensor& tensor, Layout layout) {
  const core::QU& lattice = core::Qu(tensor.format());
  const bool profile_q = (static_cast<int>(tensor.format()) & 1) == 0;
  int32_t steps[32] = {};
  for (int g = 0; g < lattice.nG; ++g) steps[g] = lattice.D[g];
  const MfwGeometry geometry(lattice.w, tensor.Rows(), tensor.Cols(),
                             profile_q ? Profile::kQ : Profile::kU, layout);
  std::vector<uint8_t> bytes =
      BlankMfw(geometry, tensor.Scale() - lattice.h, steps);
  uint8_t* elements = bytes.data() + geometry.elem_offset;
  for (size_t r = 0; r < tensor.Rows(); ++r) {
    for (size_t k = 0; k < tensor.Cols(); ++k) {
      geometry.WriteCode(elements, r, k, tensor.Get(r, k));
    }
  }
  return bytes;
}

void CheckOperands(const mf_tensor* a, const mf_tensor* b, const char* what) {
  Need(a, what);
  Need(b, what);
  if (a->tensor.Cols() > UINT32_MAX)
    throw std::invalid_argument("the operands have more than 2^32 - 1 columns");
}

}  // namespace

void TensorFromValues(const void* values, mf_dtype type, size_t rows,
                      size_t cols, mf_format format, int scale, int block,
                      mf_tensor** out) {
  Need(values, "values");
  Need(out, "out");
  CheckType(type);
  if (rows == 0 || cols == 0)
    throw std::invalid_argument("rows and cols of a tensor are positive");
  if (block < 0 || block % 8 != 0)
    throw std::invalid_argument("the block is 0 or a multiple of 8");
  CheckScale(scale, true);
  const core::Format f = ToFormat(format, false);
  const bool f32 = type == MF_F32;
  const float* x32 = static_cast<const float*>(values);
  const uint16_t* x16 = static_cast<const uint16_t*>(values);
  RequireCpu();
  auto t = std::make_unique<mf_tensor>();
  if (block == 0) {
    t->tensor = f32 ? core::Quantize(x32, rows, cols, f, scale)
                    : core::Quantize(x16, rows, cols, SourceOf(type), f, scale);
  } else {
    core::QuantOptions options;
    options.tensor_scale = scale;
    t->tensor = f32 ? core::QuantizeBlocked(x32, rows, cols, f, block, options)
                    : core::QuantizeBlocked(x16, rows, cols, SourceOf(type), f,
                                            block, options);
  }
  *out = t.release();
}

void TensorGetInfo(const mf_tensor* t, mf_tensor_info* info) {
  Need(t, "t");
  Need(info, "info");
  info->rows = t->tensor.Rows();
  info->cols = t->tensor.Cols();
  info->format = static_cast<mf_format>(t->tensor.format());
  info->scale = t->tensor.Scale();
  info->block = t->tensor.Block();
  info->flags = t->tensor.flags;
}

void TensorToValues(const mf_tensor* t, mf_dtype type, void* out) {
  Need(t, "t");
  Need(out, "out");
  CheckType(type);
  RequireCpu();
  if (type == MF_F32) {
    core::Dequantize(t->tensor, static_cast<float*>(out));
    return;
  }
  const std::vector<float> values = core::Dequantize(t->tensor);
  StoreValues(values.data(), values.size(), type, out);
}

void TensorRequantize(const mf_tensor* t, mf_format format, int scale,
                      mf_tensor** out) {
  Need(t, "t");
  Need(out, "out");
  CheckScale(scale, false);
  const core::Format f = ToFormat(format, false);
  RequireCpu();
  auto y = std::make_unique<mf_tensor>();
  y->tensor = core::Requantize(t->tensor, f, scale);
  *out = y.release();
}

void TensorGemm(const mf_tensor* a, const mf_tensor* b, const mf_tensor* c,
                const mf_tensor_gemm_options* options, mf_tensor** out) {
  CheckOperands(a, b, "the operands");
  Need(out, "out");
  core::Options o;
  if (options != nullptr) {
    CheckScale(options->scale, false);
    o.out = ToFormat(options->format, true);
    o.scale = options->scale;
    o.alpha = core::Scalar::Fp32(options->alpha);
    o.beta = core::Scalar::Fp32(options->beta);
  }
  RequireCpu();
  auto d = std::make_unique<mf_tensor>();
  d->tensor =
      core::Gemm(a->tensor, b->tensor, o, c == nullptr ? nullptr : &c->tensor);
  *out = d.release();
}

namespace {

// The lattice integers of the codes of a format, signed: the table of the
// decoder of its profile.
std::vector<int32_t> LatticeTable(core::Format f) {
  const core::QU& q = core::Qu(f);
  std::vector<int32_t> table(size_t(1) << core::BitsOf(f));
  for (size_t c = 0; c < table.size(); ++c)
    table[c] = core::QuDec(q, uint32_t(c));
  return table;
}

// Writes the lattice integers of the `n` codes of a packed row of `width` bits.
void UnpackRow(const uint8_t* row, size_t n, int width, const int32_t* table,
               int32_t* out) {
  const uint32_t mask = (1u << width) - 1;
  for (size_t k = 0; k < n; ++k) {
    const size_t bit = k * size_t(width), j = bit >> 3;
    const uint32_t v = uint32_t(row[j]) | uint32_t(row[j + 1]) << 8 |
                       uint32_t(row[j + 2]) << 16;
    out[k] = table[(v >> (bit & 7)) & mask];
  }
}

// Throws std::invalid_argument unless `y` is an MF16-A tensor of
// rows x cols values with its buffers and `ko` is MF_AUTO or -4096 .. 4096.
void CheckActsOutput(const mf_acts_ref* y, size_t rows, size_t cols, int ko,
                     const char* who) {
  if (y->codes == nullptr || y->scales == nullptr || y->width != 16 ||
      y->rows != rows || y->cols != cols)
    throw std::invalid_argument(std::string(who) +
                                ": y is MF16-A of the rows of a x the rows of "
                                "b values, with its codes and scale bytes");
  if (ko != MF_AUTO && (ko < -4096 || ko > 4096))
    throw std::invalid_argument(std::string(who) + ": ko is -4096 .. 4096");
}

// Writes the exact sums `num` (index feature * tokens + token, the value of a
// sum being the integer times 2^q) as MF16-A into `y`: the output exponent is
// `ko`, or with MF_AUTO the smallest one under which no sum saturates.
void StoreMf16a(const std::vector<i128>& num, size_t features, size_t tokens,
                int q, int ko, mf_acts_ref* y) {
  if (ko == MF_AUTO) {
    u128 peak = 0;
    for (const i128 v : num)
      // cppcheck-suppress useStlAlgorithm
      peak = std::max(peak, v < 0 ? u128(0) - u128(v) : u128(v));
    ko = KoOfBound(std::ldexp(double(peak), q) * (1 + 0x1p-20), Output::kMf16a);
  }
  Out out;
  out.code = static_cast<uint16_t*>(y->codes);
  out.scale = y->scales;
  out.ystride = Mf16aYstride(features);
  out.sstride = Mf16aSstride(features);
  Mf16aEncode(num.data(), features, tokens, q - ko + 13, out);
  y->kx = ko;
}

}  // namespace

void TensorLinear(const mf_tensor* w, const mf_acts_ref* x, mf_acts_ref* y,
                  int ko, const mf_options* options) {
  Need(w, "w");
  Need(x, "x");
  Need(y, "y");
  if (options != nullptr && options->device != MF_DEVICE_CPU)
    throw NotBuiltError("mf_tensor_linear runs on the CPU");
  if (x->codes == nullptr || x->scales == nullptr || x->rows == 0 ||
      x->cols == 0 || x->cols % 32 != 0 || x->cols > kMaxCols ||
      (x->width != 8 && x->width != 16))
    throw std::invalid_argument(
        "mf_tensor_linear: x is an MF-A tensor of rows x cols values (cols % "
        "32 == 0, width 8 or 16) with its codes and scale bytes");
  const core::Tensor& weights = w->tensor;
  const size_t N = x->rows, M = weights.Rows(), K = x->cols;
  if (K != weights.Cols())
    throw std::invalid_argument(
        "mf_tensor_linear: the operands differ in cols");
  if (y->codes == nullptr || y->scales == nullptr || y->width != 16 ||
      y->rows != N || y->cols != M)
    throw std::invalid_argument(
        "mf_tensor_linear: y is MF16-A of x rows x w rows values, with its "
        "codes and scale bytes");
  if (ko != MF_AUTO && (ko < -4096 || ko > 4096))
    throw std::invalid_argument("mf_tensor_linear: ko is -4096 .. 4096");
  RequireCpu();

  // The activations: the lattice integers, and the factor (8 + i) of every
  // block and its shift x, from the scale byte 8 x + i.
  const int xw = x->width;
  const size_t nb = K / 32;
  const std::vector<int32_t> x_table =
      LatticeTable(xw == 8 ? core::Format::kMF8U : core::Format::kMF16U);
  std::vector<int32_t> xk(N * K);
  std::vector<int> xfactor(N * nb), xshift(N * nb);
  const size_t code_stride = Align16(K * size_t(xw / 8)),
               scale_stride = Align16(nb);
  const uint8_t* codes = static_cast<const uint8_t*>(x->codes);
  for (size_t n = 0; n < N; ++n) {
    const uint8_t* row = codes + n * code_stride;
    for (size_t k = 0; k < K; ++k) {
      uint32_t c = row[k * size_t(xw / 8)];
      if (xw == 16) c |= uint32_t(row[2 * k + 1]) << 8;
      xk[n * K + k] = x_table[c];
    }
    for (size_t b = 0; b < nb; ++b) {
      const uint32_t c = x->scales[n * scale_stride + b];
      xfactor[n * nb + b] = int(8 + (c & 7));
      xshift[n * nb + b] = int((c >> 3) & 15);
    }
  }

  // The weights row by row against every activation row: the exact sum
  // sum_b (8 + i_b) 2^x_b sum_k Kx Kw [Kmult] as a 128-bit integer.
  const std::vector<int32_t> w_table = LatticeTable(weights.format());
  const int block = weights.Block();
  const bool blocked = block != 0;
  const size_t seg = blocked ? std::gcd(size_t(32), size_t(block)) : 32;
  const core::QU& scale_q = core::Qu(core::kScaleFormat);
  std::vector<i128> num(M * N);
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    std::vector<int32_t> kw(K);
    std::vector<int64_t> mult(blocked ? K / seg : 0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (size_t m = 0; m < M; ++m) {
      UnpackRow(weights.Row(m), K, weights.Width(), w_table.data(), kw.data());
      for (size_t s = 0; s < mult.size(); ++s)
        mult[s] =
            core::QuDec(scale_q, weights.Bscale(m, s * seg / size_t(block)));
      for (size_t n = 0; n < N; ++n) {
        const int32_t* kx = &xk[n * K];
        i128 acc = 0;
        for (size_t b = 0; b < nb; ++b) {
          int64_t sum = 0;
          for (size_t j = b * 32; j < b * 32 + 32; j += seg) {
            int64_t d = 0;
            for (size_t t = 0; t < seg; ++t)
              d += int64_t(kx[j + t]) * int64_t(kw[j + t]);
            sum += blocked ? d * mult[j / seg] : d;
          }
          acc += i128(sum * xfactor[n * nb + b]) << xshift[n * nb + b];
        }
        num[m * N + n] = acc;
      }
    }
  }

  // The value of the sum is acc 2^q.
  const int q = x->kx - (xw == 8 ? 5 : 16) + weights.Scale() -
                core::LatticeH(weights.format()) -
                (blocked ? core::kScaleH : 0);
  StoreMf16a(num, M, N, q, ko, y);
}

void TensorGemmActs(const mf_tensor* a, const mf_tensor* b, mf_acts_ref* y,
                    int ko) {
  CheckOperands(a, b, "the operands");
  Need(y, "y");
  CheckActsOutput(y, a->tensor.Rows(), b->tensor.Rows(), ko,
                  "mf_tensor_gemm_acts");
  RequireCpu();
  const size_t tokens = a->tensor.Rows(), features = b->tensor.Rows();
  std::vector<i128> sums;
  const int q = core::GemmSums(a->tensor, b->tensor, sums);
  // The index of a sum for the encoder is feature * tokens + token.
  std::vector<i128> num(sums.size());
  for (size_t token = 0; token < tokens; ++token)
    for (size_t feature = 0; feature < features; ++feature)
      num[feature * tokens + token] = sums[token * features + feature];
  StoreMf16a(num, features, tokens, q, ko, y);
}

const MfwView* TensorMfw(const mf_tensor* t, Layout layout) {
  Need(t, "t");
  if (t->tensor.Block() != 0) return nullptr;
  RequireCpu();
  const size_t index = static_cast<size_t>(layout);
  std::call_once(t->kernel_once[index], [&] {
    t->kernel_bytes[index] = KernelBytes(t->tensor, layout);
    t->kernel_view[index] =
        ParseMfw(t->kernel_bytes[index].data(), t->kernel_bytes[index].size());
  });
  return &t->kernel_view[index];
}

#if MF_BUILT_CUDA
const cuda::DeviceMfw& TensorDevice(const mf_tensor* t, int device) {
  const MfwView* view = TensorMfw(t, Layout::kLane);
  if (view == nullptr)
    throw NotBuiltError("the tensors with blocks run on the CPU");
  mf_tensor* tensor = const_cast<mf_tensor*>(t);
  const std::lock_guard<std::mutex> lock(tensor->device_mutex);
  std::unique_ptr<cuda::DeviceMfw>& copy = tensor->device[device];
  if (!copy) copy = std::make_unique<cuda::DeviceMfw>(*view);
  return *copy;
}

namespace {

// Returns the copy of the tensor `t` on the device `device` (the current
// device), made on the first call and kept with the tensor.
const cuda::DeviceCoreTensor& CoreOnDevice(const mf_tensor* t, int device) {
  mf_tensor* tensor = const_cast<mf_tensor*>(t);
  const std::lock_guard<std::mutex> lock(tensor->device_mutex);
  std::unique_ptr<cuda::DeviceCoreTensor>& copy = tensor->device_core[device];
  if (!copy) copy = std::make_unique<cuda::DeviceCoreTensor>(tensor->tensor);
  return *copy;
}

// Throws std::invalid_argument for what the kernels of a device do not do:
// they compute D = Q(A B^T), alpha is 1 and there is no C.
void CheckDeviceProduct(const mf_tensor* c, const mf_tensor_gemm_options* o) {
  if (c != nullptr)
    throw std::invalid_argument("on a CUDA device there is no C: c is NULL");
  if (o != nullptr && !(o->alpha == 1.0f && std::isfinite(o->beta)))
    throw std::invalid_argument(
        "on a CUDA device alpha is 1 and beta is a finite float");
}

}  // namespace

void TensorGemmCuda(const mf_tensor* a, const mf_tensor* b, const mf_tensor* c,
                    const mf_tensor_gemm_options* options, int device,
                    cudaStream_t stream, mf_tensor** out) {
  CheckOperands(a, b, "the operands");
  Need(out, "out");
  CheckDeviceProduct(c, options);
  core::Format format = core::Format::kSame;
  int scale = 0;
  if (options != nullptr) {
    CheckScale(options->scale, false);
    format = ToFormat(options->format, true);
    scale = options->scale;
  }
  auto d = std::make_unique<mf_tensor>();
  d->tensor = cuda::GemmCore(CoreOnDevice(a, device), CoreOnDevice(b, device),
                             format, scale, stream);
  *out = d.release();
}

void TensorGemmActsCuda(const mf_tensor* a, const mf_tensor* b, mf_acts_ref* y,
                        int ko, int device, cudaStream_t stream) {
  CheckOperands(a, b, "the operands");
  Need(y, "y");
  CheckActsOutput(y, a->tensor.Rows(), b->tensor.Rows(), ko,
                  "mf_tensor_gemm_acts");
  cuda::ActRef result{y->codes, y->scales, y->rows, y->cols, y->width, y->kx};
  std::optional<int> output_exponent;
  if (ko != MF_AUTO) output_exponent = ko;
  y->kx = cuda::GemmCoreMf16a(CoreOnDevice(a, device), CoreOnDevice(b, device),
                              result, output_exponent, stream);
}
#endif

// The C interface owns its tensors by pointer.
// NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
void TensorFree(mf_tensor* t) { delete t; }

}  // namespace mf::detail
