// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the dot-product kernels on CUDA devices (compute capability 6.1 and
// newer): Y = X W^T for BSMF weights and MF8-A or MF16-A activations, exact,
// rounded once to MF16 or MF16-A. The results are bit-identical to those of the
// CPU kernels (mf/gemm.hpp).
//
//   mf::cuda::DeviceWeights dw(w);   the weights in device memory (once per
//                                    tensor)
//   mf::cuda::DeviceActs dx(x);      the activations: their packed codes and
//                                    scale bytes (the GEMV kernels get int8
//                                    planes of them on first use)
//   mf::cuda::DeviceResult dy(dw, dx, mf::Output::kMf16a);
//   mf::cuda::Gemm(dw, dx, ko, dy);  the kernels of the formats of dw and dx;
//                                    with -DMF_WEIGHTS / -DMF_ACTS only those
//                                    (config.hpp)
//   mf::Mf16aResult y = mf::cuda::DownloadMf16a(dy);
// The calls are asynchronous on Options::stream except the constructors, the
// first materialization of activation planes and the downloads, which wait.
// Errors throw std::runtime_error (CUDA) or
// std::invalid_argument (shapes, formats).
#ifndef MF_CUDA_HPP_
#define MF_CUDA_HPP_
#include "mf/cuda/tensors.hpp"
namespace mf::cuda {
// Y = X W^T into y with the output scale 2^ko: the kernels of the formats of
// the operands among the built ones.
inline void Gemm(const DeviceWeights& w, const DeviceActs& x,
                 [[maybe_unused]] int ko, DeviceResult& y,
                 [[maybe_unused]] const Options& opt = {}) {
  detail::Check(w, x, y);
  if (!AllowedActs(x.Width())) detail::NotBuilt(w, x);
#define MF_TRY_(W_, B_)                                            \
  if constexpr (Allowed(W_, B_))                                   \
    if (w.Width() == (W_) && w.Block() == (B_)) {                  \
      const bool q = w.profile() == Profile::kQ;                   \
      if (x.Width() == 8) {                                        \
        if constexpr (AllowedActs(8)) {                            \
          if (q)                                                   \
            detail::GemmCuda<W_, B_, 8, true>(w, x, ko, y, opt);   \
          else                                                     \
            detail::GemmCuda<W_, B_, 8, false>(w, x, ko, y, opt);  \
          return;                                                  \
        }                                                          \
      } else {                                                     \
        if constexpr (AllowedActs(16)) {                           \
          if (q)                                                   \
            detail::GemmCuda<W_, B_, 16, true>(w, x, ko, y, opt);  \
          else                                                     \
            detail::GemmCuda<W_, B_, 16, false>(w, x, ko, y, opt); \
          return;                                                  \
        }                                                          \
      }                                                            \
    }
  MF_BUILT_WEIGHTS(MF_TRY_)
#undef MF_TRY_
  detail::NotBuilt(w, x);
}
namespace detail {
// The product of MF weights of width kW and activations of kXw bits: the
// kernels of the profile of `w`.
template <int kW, int kXw>
void GemmMfwProfile(const DeviceMfw& w, const DeviceActs& x, int ko,
                    DeviceResult& y, const Options& opt) {
  if (w.profile() == Profile::kQ)
    GemmCudaMfw<kW, kXw, true>(w, x, ko, y, opt);
  else
    GemmCudaMfw<kW, kXw, false>(w, x, ko, y, opt);
}
// The same for the format of the activations of `x` among the built ones.
template <int kW>
void GemmMfwWidth(const DeviceMfw& w, const DeviceActs& x, int ko,
                  DeviceResult& y, const Options& opt) {
  if (x.Width() == 8) {
    if constexpr (AllowedActs(8)) {
      GemmMfwProfile<kW, 8>(w, x, ko, y, opt);
      return;
    }
  } else {
    if constexpr (AllowedActs(16)) {
      GemmMfwProfile<kW, 16>(w, x, ko, y, opt);
      return;
    }
  }
  NotBuilt(w, x);
}
}  // namespace detail
// Y = X W^T into y with the output scale 2^ko for MF weights without blocks
// (formats/mfw.hpp): the tile kernels of the width and the profile of `w` and
// of the format of the activations, at every number of activation rows.
inline void Gemm(const DeviceMfw& w, const DeviceActs& x, int ko,
                 DeviceResult& y, const Options& opt = {}) {
  detail::Check(w, x, y);
  switch (w.Width()) {
    case 4:
      detail::GemmMfwWidth<4>(w, x, ko, y, opt);
      break;
    case 6:
      detail::GemmMfwWidth<6>(w, x, ko, y, opt);
      break;
    case 8:
      detail::GemmMfwWidth<8>(w, x, ko, y, opt);
      break;
    default:
      detail::GemmMfwWidth<16>(w, x, ko, y, opt);
  }
}
// The kernels of weight format W and activation format A only.
template <class W, class A>
void Gemm(const DeviceWeights& w, const DeviceActs& x, int ko, DeviceResult& y,
          const Options& opt = {}) {
  static_assert(
      Built(W::kWidth, W::kBlock) && BuiltActs(A::kWidth),
      "this format is not in the build (CMake options MF_WEIGHTS and MF_ACTS)");
  detail::Check(w, x, y);
  if (w.Width() != W::kWidth || w.Block() != W::kBlock ||
      x.Width() != A::kWidth)
    throw std::invalid_argument(
        "mf::cuda::Gemm:the tensors are of other formats");
  if (w.profile() == Profile::kQ)
    detail::GemmCuda<W::kWidth, W::kBlock, A::kWidth, true>(w, x, ko, y, opt);
  else
    detail::GemmCuda<W::kWidth, W::kBlock, A::kWidth, false>(w, x, ko, y, opt);
}
}  // namespace mf::cuda
#endif  // MF_CUDA_HPP_
