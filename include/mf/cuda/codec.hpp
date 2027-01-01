// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | MF-A activation tensors in device memory that the caller owns, and the
// operations on them that run on the device: casts from and to the floating
// types of the framework, the product, and what the product needs of its
// operands. An MF-A tensor is the codes and the scale bytes of ActView (rows
// of codes, rows of scale bytes, no header): the output of a product (MF16-A,
// its exponent kx the output scale ko) is the input of the next one as it is.
//
//   mf::cuda::ActRef x{codes, scales, rows, cols, 16, kx};
//   mf::cuda::CastToActs(values, mf::cuda::Dtype::kBf16, x, stream);
//   mf::cuda::Linear(w, x, y, ko, stream);          y: MF16-A, y.kx = ko
//   mf::cuda::CastActs(y, mf::cuda::Dtype::kBf16, out, stream);
//
// All the calls are asynchronous on `stream` except the ones that return a
// value read back from the device (FindExponent, ActivationL1), which
// synchronize it. Errors throw std::runtime_error (CUDA) or
// std::invalid_argument (shapes, formats).
#ifndef MF_CUDA_CODEC_HPP_
#define MF_CUDA_CODEC_HPP_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mf/cuda/tensors.hpp"
#include "mf/ops.hpp"

namespace mf::cuda {

// Waits for the current device and releases its cached stream workspaces.
void TrimWorkspace();

// The element types of the floating-point buffers of the caller.
enum class Dtype : uint8_t { kF32 = 0, kF16 = 1, kBf16 = 2 };

// An MF-A tensor in device memory: rows x cols values of `width` bits (8:
// MF8-A, 16: MF16-A) with the exponent kx. The rows of codes are
// ActCodeStride bytes apart, the rows of scale bytes ActScaleStride. The
// operands of a product and the tensors to encode have cols % 32 == 0; the
// output of a product has any number of columns (the last block is partial).
struct ActRef {
  void* codes = nullptr;
  uint8_t* scales = nullptr;
  size_t rows = 0, cols = 0;
  int width = 16;
  int kx = 0;
};

// Returns the bytes of a row of codes and of a row of scale bytes of a tensor
// of `cols` values of `width` bits (16-byte rows, as ActView).
constexpr size_t ActCodeStride(size_t cols, int width) {
  return Align16(cols * size_t(width / 8));
}
constexpr size_t ActScaleStride(size_t cols) {
  return Align16((cols + 31) / 32);
}

// Encodes rows x cols values of type `type` (device memory, row-major, cols %
// 32 == 0, finite) into `y` with the exponent y.kx: the bytes of
// EncodeMf8a / EncodeMf16a of the host.
void CastToActs(const void* values, Dtype type, const ActRef& y,
                cudaStream_t stream);

// Returns the exponent kx that EncodeMf8a / EncodeMf16a choose for the
// values: the one that puts the smallest nonzero block at the scale byte 0.
// Reads a result back, so it waits for `stream`; throws for a NaN or an
// infinity.
int FindExponent(const void* values, Dtype type, size_t rows, size_t cols,
                 int width, cudaStream_t stream);

// Writes the values of `x` as elements of type `type` (rows x cols).
void CastActs(const ActRef& x, Dtype type, void* out, cudaStream_t stream);

// Writes the values of the weights as elements of type `type` (rows x cols).
void CastWeights(const DeviceWeights& w, Dtype type, void* out,
                 cudaStream_t stream);

// Returns the largest row sum of |K| mu 2^e, with e the block exponent
// from the scale byte (ActivationL1 of the host). Waits for `stream`.
double ActivationL1(const ActRef& x, cudaStream_t stream);

// Returns e such that every value of x is below 2^e (the order of magnitude of
// its largest element; INT32_MIN for a tensor of zeros). Reads a result back,
// so it waits for `stream`.
int PeakExponent(const ActRef& x, cudaStream_t stream);

// The exponents of the values of the operands of add differ by at most this
// (kMaxExponentGap of kernels/reference/ops.hpp).
constexpr int kMaxAddExponentGap = 64;

// Computes y = a + b, or y = a b elementwise: the exact result rounded once to
// MF16-A with the output scale 2^ko (y.kx = ko), as kernels/reference/ops.hpp.
// The operands and y have the same rows x cols (cols % 32 == 0); the operands
// are MF8-A or MF16-A in any pair. add needs the exponents kx - h of the
// operands to differ by at most kMaxAddExponentGap.
void Add(const ActRef& a, const ActRef& b, ActRef& y, int ko,
         cudaStream_t stream);
void Multiply(const ActRef& a, const ActRef& b, ActRef& y, int ko,
              cudaStream_t stream);

// Computes y = x W^T: the exact product rounded once to MF16-A, in the buffers
// of `y` (y.width = 16, y.rows = x.rows, y.cols = w.rows()); y.kx is set to the
// output scale `ko`. The planes the kernels read are made in a workspace of
// the library for the stream.
void Linear(const DeviceWeights& w, const ActRef& x, ActRef& y, int ko,
            cudaStream_t stream);

// Caller-owned, 16-byte-aligned device memory for the activation planes.
// Keep it alive through stream completion and any replay of a graph using it.
struct LinearWorkspace {
  void* data = nullptr;
  size_t bytes = 0;
};
// Bytes for the planes of x, or zero when BSMF uses only the packed-code tile.
// The cached overloads refuse graph capture; use caller storage for graphs.
size_t LinearWorkspaceBytes(const DeviceWeights& w, const ActRef& x);
size_t LinearWorkspaceBytes(const DeviceMfw& w, const ActRef& x);
void Linear(const DeviceWeights& w, const ActRef& x, ActRef& y, int ko,
            LinearWorkspace workspace, cudaStream_t stream);

// The functions of a layer on MF-A tensors (mf/ops.hpp), the same bits as on
// the host: y = f(x), or f(x, x2) for the functions of two tensors of one
// shape, rounded once into MF16-A with the output scale 2^ko (y.kx = ko). y is
// MF16-A of the shape of x (cols % 32 == 0), in the buffers of the caller; the
// operands are MF8-A or MF16-A in any pair. With ko = kAutoOutputScale the
// function chooses the scale from its results: it runs twice and waits for
// `stream`. `flags` (may be null) receives kFlagInvalid, kFlagOverflow; they
// are read back, so the call waits too.
//
//   mf::cuda::Apply(mf::Function::kGelu, x, y, ko, nullptr, stream);
//   mf::cuda::SwiGlu(gate, up, y, ko, stream);
using mf::Function;
using mf::kAutoOutputScale;
void Apply(Function function, const ActRef& x, const ActRef& x2, ActRef& y,
           int ko, unsigned* flags, cudaStream_t stream);
inline void Apply(Function function, const ActRef& x, ActRef& y, int ko,
                  unsigned* flags, cudaStream_t stream) {
  Apply(function, x, ActRef{}, y, ko, flags, stream);
}
inline void SwiGlu(const ActRef& gate, const ActRef& up, ActRef& y, int ko,
                   cudaStream_t stream) {
  Apply(Function::kSwiGlu, gate, up, y, ko, nullptr, stream);
}
inline void Silu(const ActRef& x, ActRef& y, int ko, cudaStream_t stream) {
  Apply(Function::kSilu, x, y, ko, nullptr, stream);
}

// Computes y = x gain / sqrt(mean of x^2 along the row + eps), eps =
// eps_mantissa 2^eps_exponent positive, gain a tensor of one row of the
// columns of x: as Apply.
void RmsNorm(const ActRef& x, const ActRef& gain, uint32_t eps_mantissa,
             int eps_exponent, ActRef& y, int ko, cudaStream_t stream);

// The same for MF weights without blocks (formats/mfw.hpp): y = x W^T with the
// kernels of the width and the profile of `w`.
void LinearMfw(const DeviceMfw& w, const ActRef& x, ActRef& y, int ko,
               cudaStream_t stream);
void LinearMfw(const DeviceMfw& w, const ActRef& x, ActRef& y, int ko,
               LinearWorkspace workspace, cudaStream_t stream);

}  // namespace mf::cuda

#endif  // MF_CUDA_CODEC_HPP_
