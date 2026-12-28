// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// One instantiation of the BSMF CUDA kernels: -DIW=<4|6> -DIB=<8|16|32> -DIN=<0 for the GEMM kernel, 1..8 for the GEMV kernel with N activation rows>.
#define BSMF_KERNELS_ONLY
#include "bsmf_kernels.cuh"
#if !defined(IW) || !defined(IB) || !defined(IN)
#error "define IW, IB and IN"
#endif
namespace bsmf { namespace cuda {
#if IN == 0
template void run_gemm<IW, IB>(const Args&, size_t, cudaStream_t);
#else
template void run_gemv<IW, IB, IN>(const Args&, int, cudaStream_t);
#endif
}}
