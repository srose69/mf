// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The CUDA product of one format of the weights (kWidth, kBlock) and of the
// activations (kActBits) on the kernels of kernels/cuda (int8 dot products
// into int32, compute capability 6.1 and newer). An instance file of the
// build (kernels/cuda/instances.cmake) includes the headers of the formats
// before this file; it does not include the choice among the formats
// (mf/cuda.hpp), which would instantiate this template for every format here.
#ifndef MF_SRC_CUDA_ENTRY_CUH_
#define MF_SRC_CUDA_ENTRY_CUH_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/cuda/entry.cuh"
#include "mf/cuda/tensors.hpp"

namespace mf::cuda::detail {

// Returns `value` as a size or stride of a kernel argument: the kernels index
// with 32 bits (kernels/cuda/common/args.hpp).
inline unsigned Fit32(size_t value, const char* what) {
  if (value > UINT32_MAX) {
    throw std::invalid_argument(
        std::string("mf::cuda::Gemm:") + what +
        " does not fit the 32-bit indexes of the kernels");
  }
  return static_cast<unsigned>(value);
}

// Returns the arguments of the kernels for a product.
inline kernels::Args KernelArgs(const DeviceWeights& w, const DeviceActs& x,
                                int ko, DeviceResult& y, const Options& opt,
                                const int8_t* planes) {
  kernels::Args g{};
  g.elements = w.Elem();
  g.relative_codes = w.Relcode();
  g.row_codes = w.Rowcode();
  g.element_stride = Fit32(w.ElementStride(), "a row of the weights");
  g.relative_stride = Fit32(w.RelativeStride(), "the relative codes of a row");
  // Only the GEMV kernels read the planes; the tile reads the packed codes. An
  // object without planes (borrowed codes) has the tile for every token.
  g.plane0 = planes;
  g.plane1 = g.plane0 != nullptr ? g.plane0 + x.Plane() : nullptr;
  g.plane_stride = g.plane0 != nullptr
                       ? Fit32(x.Plane(), "the plane of the activations")
                       : 0;
  g.act_scales = x.Scales();
  g.act_scale_stride = Fit32(x.ScaleStride(), "a row of the scale bytes");
  g.cols = Fit32(w.Cols(), "the row length");
  g.rows = Fit32(w.Rows(), "the number of weight rows");
  g.exact_hi = y.ExactHi();
  g.exact_lo = y.ExactLo();
  g.codes = y.Codes();
  g.out_stride = Fit32(x.Rows(), "the number of activation rows");
  if (y.Kind() == Output::kMf16a) g.out_scales = y.Scales();
  g.code_stride = g.codes_left = Fit32(y.Ystride(), "a row of MF16-A codes");
  g.scale_stride_out = g.scales_left =
      Fit32(y.Sstride(), "a row of MF16-A scale bytes");
  Mf16Scales(w.Scale(), x.Exponent(), ko, g.tensor_mantissa, g.tensor_exponent);
  g.table_t = w.TableT();
  g.table_q = w.TableQ();
  g.lattice = w.Lattice();
  g.dependency_mask = 0;
  g.ctas = opt.ctas;
  g.act_codes = x.Codes();
  g.act_code_stride = Fit32(x.CodeStride(), "a row of packed activations");
#ifdef MF_PROBE_COUNT
  g.probe = ProbeCounters();
#endif
  return g;
}

template <int kWidth, int kBlock, int kActBits, bool kQ>
void GemmCuda(const DeviceWeights& w, const DeviceActs& x, int ko,
              DeviceResult& y, const Options& opt) {
  const unsigned tokens = static_cast<unsigned>(x.Rows());
  const unsigned gemv =
      kQ || opt.tile_only ? 0 : kernels::GemvTokens<kWidth, kBlock>(tokens);
  if (x.Codes() == nullptr && gemv != tokens) {
    throw std::invalid_argument(
        "mf::cuda::Gemm: the tile reads the packed codes of the activations; "
        "activations borrowed as planes serve only the GEMV kernels");
  }
  const int8_t* planes = gemv != 0 ? x.Planes(opt.stream) : nullptr;
  if (x.Codes() == nullptr && planes == nullptr) {
    throw std::invalid_argument("mf::cuda::Gemm: missing activation planes");
  }
  const bool tile_only = opt.tile_only || (gemv != 0 && planes == nullptr);
  const kernels::Args args = KernelArgs(w, x, ko, y, opt, planes);
  y.ko = ko;
  kernels::Gemm<kWidth, kBlock, kActBits, kQ>(
      args, x.Rows(), opt.rows_per_warp, tile_only, opt.stream,
      opt.index_limit != 0 ? opt.index_limit : kernels::kIndexLimit);
}

// Returns the arguments of the kernels for a product of MF weights: no
// relative codes, no row codes, the output scaling of MfwScales (the
// significand is 1).
inline kernels::Args KernelArgs(const DeviceMfw& w, const DeviceActs& x, int ko,
                                DeviceResult& y, const Options& opt) {
  kernels::Args g{};
  g.elements = w.Elem();
  g.element_stride = Fit32(w.ElementStride(), "a row of the weights");
  g.plane0 = x.Planes(opt.stream);
  if (g.plane0 == nullptr) {
    throw std::invalid_argument(
        "mf::cuda::GemmMfw: borrowed packed codes need materialized planes");
  }
  g.plane1 = g.plane0 + x.Plane();
  g.plane_stride = Fit32(x.Plane(), "the plane of the activations");
  g.act_scales = x.Scales();
  g.act_scale_stride = Fit32(x.ScaleStride(), "a row of the scale bytes");
  g.cols = Fit32(w.Cols(), "the row length");
  g.rows = Fit32(w.Rows(), "the number of weight rows");
  g.exact_hi = y.ExactHi();
  g.exact_lo = y.ExactLo();
  g.codes = y.Codes();
  g.out_stride = Fit32(x.Rows(), "the number of activation rows");
  if (y.Kind() == Output::kMf16a) g.out_scales = y.Scales();
  g.code_stride = g.codes_left = Fit32(y.Ystride(), "a row of MF16-A codes");
  g.scale_stride_out = g.scales_left =
      Fit32(y.Sstride(), "a row of MF16-A scale bytes");
  g.tensor_mantissa = 1;
  g.tensor_exponent = MfwScales(w.Exponent(), x.Exponent(), ko);
  g.lattice = w.Lattice();
  g.ranges = w.Ranges();
  g.dependency_mask = 0;
  g.ctas = opt.ctas;
#ifdef MF_PROBE_COUNT
  g.probe = ProbeCounters();
#endif
  return g;
}

template <int kWidth, int kActBits, bool kQ>
void GemmCudaMfw(const DeviceMfw& w, const DeviceActs& x, int ko,
                 DeviceResult& y, const Options& opt) {
  const kernels::Args args = KernelArgs(w, x, ko, y, opt);
  y.ko = ko;
  kernels::GemmMfw<kWidth, kActBits, kQ>(
      args, x.Rows(), opt.stream,
      opt.index_limit != 0 ? opt.index_limit : kernels::kIndexLimit);
}

}  // namespace mf::cuda::detail

#endif  // MF_SRC_CUDA_ENTRY_CUH_
