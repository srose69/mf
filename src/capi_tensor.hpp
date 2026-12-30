// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF tensors of the C interface (mf/mf.h) over the core library. The
// functions are those of capi.cpp without the guard: they throw
// std::invalid_argument for an invalid argument and mf::NotBuiltError where the
// CPU has no kernels for them. They live in their own translation unit because
// the core library is compiled for the instruction set of the CPU kernels.
#ifndef MF_SRC_CAPI_TENSOR_HPP_
#define MF_SRC_CAPI_TENSOR_HPP_

#include <cstddef>

#include "mf/config.hpp"
#include "mf/formats/elements.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/mf.h"
#if MF_BUILT_CUDA
#include "mf/cuda/tensors.hpp"
#endif

namespace mf::detail {

void TensorFromValues(const void* values, mf_dtype type, size_t rows,
                      size_t cols, mf_format format, int scale, int block,
                      mf_tensor** out);
void TensorGetInfo(const mf_tensor* t, mf_tensor_info* info);
void TensorToValues(const mf_tensor* t, mf_dtype type, void* out);
void TensorRequantize(const mf_tensor* t, mf_format format, int scale,
                      mf_tensor** out);
void TensorGemm(const mf_tensor* a, const mf_tensor* b, const mf_tensor* c,
                const mf_tensor_gemm_options* options, mf_tensor** out);
// Computes A B^T as MF16-A into `y` (rows of a x rows of b, the buffers of the
// caller in host memory) at the output exponent `ko` (MF_AUTO: the smallest one
// under which no output saturates), the exact sums rounded once.
void TensorGemmActs(const mf_tensor* a, const mf_tensor* b, mf_acts_ref* y,
                    int ko);
void TensorLinear(const mf_tensor* w, const mf_acts_ref* x, mf_acts_ref* y,
                  int ko, const mf_options* options);

// Returns the weights of the tensor `t` as the kernels read them (MFW, mfw.hpp)
// in the layout `layout`, made on the first call of each layout and kept with
// the tensor; null for a tensor with blocks.
const MfwView* TensorMfw(const mf_tensor* t, Layout layout);

#if MF_BUILT_CUDA
// Returns the copy of the weights of the tensor `t` on the CUDA device `device`
// (the current device must be that one), made on the first call and kept with
// the tensor. Throws NotBuiltError for a tensor with blocks.
const cuda::DeviceMfw& TensorDevice(const mf_tensor* t, int device);

// Compute TensorGemm and TensorGemmActs on the CUDA device `device` (the
// current device must be that one) on `stream`: the tensors are copied to the
// device on their first product there and kept with the tensor. TensorGemmCuda
// returns a tensor in host memory; TensorGemmActsCuda writes into the device
// buffers of `y` and is asynchronous (with MF_AUTO it waits). They throw
// std::invalid_argument for a C or an alpha other than 1 (TensorGemmCuda) and
// for a block size that is not a multiple of 32.
void TensorGemmCuda(const mf_tensor* a, const mf_tensor* b, const mf_tensor* c,
                    const mf_tensor_gemm_options* options, int device,
                    cudaStream_t stream, mf_tensor** out);
void TensorGemmActsCuda(const mf_tensor* a, const mf_tensor* b, mf_acts_ref* y,
                        int ko, int device, cudaStream_t stream);
#endif
void TensorFree(mf_tensor* t);

}  // namespace mf::detail

#endif  // MF_SRC_CAPI_TENSOR_HPP_
