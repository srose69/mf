// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The arguments of the CUDA kernels (one struct, passed by value) and the
// entry points of the kernel instances. Host code includes this file only.
#ifndef MF_KERNELS_CUDA_COMMON_ARGS_HPP_
#define MF_KERNELS_CUDA_COMMON_ARGS_HPP_

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#ifndef MF_CUDA_CHECK
#define MF_CUDA_CHECK(x)                                                   \
  do {                                                                     \
    const cudaError_t mf_error = (x);                                      \
    if (mf_error != cudaSuccess) {                                         \
      throw std::runtime_error(std::string("CUDA: ") +                     \
                               cudaGetErrorString(mf_error) + " at " +     \
                               __FILE__ + ":" + std::to_string(__LINE__)); \
    }                                                                      \
  } while (0)
#endif

namespace mf::cuda::kernels {

// Every index and stride of a kernel is 32 bits and unsigned (an index of a
// buffer reaches 2^32): a launch addresses at most 2^32 bytes or elements of
// each buffer. Gemm() (entry.cuh) cuts a larger product into pieces of weight
// rows and activation rows that fit, a pointer to the start of a piece being
// the only 64-bit address.
constexpr uint64_t kIndexLimit = uint64_t{1} << 32;

struct Args {
  // Weights in layout kLane (formats/bsmf.hpp, formats/mfw.hpp): groups of 32
  // rows, the last one padded with zero rows. `element_stride` and
  // `relative_stride` are the bytes of the elements and of the relative codes
  // of one row (all chunks), so that the data of a group is 32 strides. MF
  // weights have no relative codes and no row codes (null).
  const uint8_t* elements;
  const uint8_t* relative_codes;
  const uint8_t* row_codes;
  unsigned element_stride, relative_stride;
  // Activations: int8 planes of the lattice integers, N x cols each. The
  // second plane is `plane1`, the third (MF16-A) `plane_stride` bytes further.
  const int8_t* plane0;
  const int8_t* plane1;
  unsigned plane_stride;
  // The scale byte of every block of 32 activations, N rows of
  // `scale_stride` bytes.
  const uint8_t* act_scales;
  unsigned act_scale_stride;
  unsigned cols, rows;  // The length of a row (K) and the weight rows (M).
  // Outputs, M x N. The exact acc Q (high and low halves, null: not
  // written) and the MF16 codes.
  int64_t* exact_hi;
  uint64_t* exact_lo;
  uint16_t* codes;
  unsigned out_stride;  // Row stride of these M x N outputs.
  // MF16-A output (`out_scales` not null): the codes Y[n][m] with the row
  // stride `code_stride` and the scale bytes of the blocks of 32 outputs
  // with the row stride `scale_stride_out`; `codes_left` and `scales_left`
  // count what is left of a row from the first row of this piece.
  uint8_t* out_scales;
  unsigned code_stride, scale_stride_out;
  unsigned codes_left, scales_left;
  // The output scaling (Mf16Scales, MfwScales for MF weights, which have the
  // significand 1): significand and exponent.
  int64_t tensor_mantissa;
  int tensor_exponent;
  // The table T of the relative codes and the lattice Q of the row scales
  // (device copies).
  const int32_t* table_t;
  const int64_t* table_q;
  // Profile Q: the lattice integer K of every magnitude index (128 int16
  // values, device copy); null for profile U.
  const int16_t* lattice;
  // MF weights of width 16 and profile Q: the starts A[G] of the 32 ranges of
  // the lattice and then their steps D[G] (64 int32 values, device copy); null
  // otherwise.
  const int32_t* ranges;
  // 0 at run time: ties the address of a GEMV activation row to the sums of
  // an earlier one (see pipeline.cuh).
  unsigned dependency_mask;
  unsigned ctas;  // CTAs of the MF16-A GEMV kernel (host side, 0: all SMs).
  // Packed MF-A codes, which the GEMM tile reads; the GEMV kernels read planes.
  const uint8_t* act_codes;
  unsigned act_code_stride;
#ifdef MF_PROBE_COUNT
  unsigned long long* probe;  // Bytes and calls of the loads (probe.cuh).
#endif
};

// The kernel instances, one per format of the weights and of the activations
// (kActBits: 8 for MF8-A, 16 for MF16-A) and, for the GEMV kernels, per
// number of activation rows (tokens) kTokens = 1 .. 8, built by CMake.
template <int kWidth, int kBlock, int kTokens, int kActBits>
void RunGemv(const Args& args, int rows_per_warp, cudaStream_t stream);
template <int kWidth, int kBlock, int kActBits, bool kQ>
void RunGemm(const Args& args, unsigned tokens, cudaStream_t stream);
// The tile of the MF weights (formats/mfw.hpp) of width kWidth: no block size.
template <int kWidth, int kActBits, bool kQ>
void RunGemmMfw(const Args& args, unsigned tokens, cudaStream_t stream);

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_ARGS_HPP_
