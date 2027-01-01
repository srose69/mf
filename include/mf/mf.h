// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The C interface of the library (libmf): BSMF weights and MF-A activations,
// their encoders, and the exact product Y = X W^T rounded once to MF16-A (or to
// MF16), on the CPU or on a CUDA device; and the general MF tensors of the core
// library with their exact product on the CPU. Every function that can fail
// returns an mf_status, and mf_last_error() gives the message of the last
// failure of the calling thread. The results do not depend on the device, the
// kernel or the number of threads.
//
//   mf_weights* w;
//   mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD, MF_PROFILE_U, NULL,
//                         &w);
//   mf_acts_ref x = {x_codes, x_scales, N, K, 16, MF_AUTO};
//   mf_acts_from_values(X, MF_F32, &x, NULL);
//   mf_acts_ref y = {y_codes, y_scales, N, M, 16, 0};
//   mf_linear(w, &x, &y, MF_AUTO, NULL);
//   mf_acts_to_values(&y, MF_F32, out, NULL);
//   mf_weights_free(w);
#ifndef MF_MF_H_
#define MF_MF_H_

#include <stddef.h>
#include <stdint.h>

#include "mf/version.h"

#if defined(_WIN32)
#define MF_API __declspec(dllexport)
#else
#define MF_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
#define MF_ENUM_BASE(type) : type
extern "C" {
#else
#define MF_ENUM_BASE(type)
#endif

// NOLINTBEGIN(modernize-use-using, performance-enum-size): a C header; its type
// names are typedefs and its enums have the size of an int (the ABI).

// The result of a call.
// Fixed underlying types let the C++ implementation validate every integer
// supplied by a C caller, including values outside the named enumerators.
typedef enum mf_status MF_ENUM_BASE(unsigned int){
    MF_OK = 0,
    // An invalid argument: a null pointer, a shape the call does not take, a
    // value outside its range.
    MF_ERROR_ARGUMENT = 1,
    // Bytes that are not a valid tensor.
    MF_ERROR_FORMAT = 2,
    // A format or a device that this build of the library does not contain.
    MF_ERROR_NOT_BUILT = 3,
    // An error of the CUDA runtime.
    MF_ERROR_CUDA = 4, MF_ERROR_MEMORY = 5, MF_ERROR_INTERNAL = 6} mf_status;

// Returns the version string of the loaded library.
MF_API const char* mf_version(void);

// Returns the message of the last failed call of this thread, "" if none.
MF_API const char* mf_last_error(void);

// Returns 1 if the library has the CUDA kernels and a device of compute
// capability 6.1 or newer is present.
MF_API int mf_has_cuda(void);

// If cuda_device has cached stream workspaces, waits for work there and
// releases the workspaces, including those of destroyed streams. Live tensor
// and weight copies are retained. Also releases core scratch on this host
// thread for that device. Call outside CUDA graph capture. Returns
// MF_ERROR_NOT_BUILT in a CPU-only build.
MF_API mf_status mf_cuda_trim_cache(int cuda_device);

// ---------------------------------------------------------------------------
// BSMF weights

typedef struct mf_weights mf_weights;

// The layout of the elements of a tensor (mf/formats/bsmf.hpp). The CPU kernels
// read MF_LAYOUT_DWORD and the CUDA kernels MF_LAYOUT_LANE; a tensor in the
// other layout is permuted on upload to a device and runs on the scalar CPU
// kernel.
typedef enum mf_layout MF_ENUM_BASE(unsigned int){
    MF_LAYOUT_LANE = 0, MF_LAYOUT_DWORD = 1} mf_layout;

// The lattice of the elements: U needs no table, Q has a table of steps.
typedef enum mf_profile MF_ENUM_BASE(unsigned int){MF_PROFILE_U = 0,
                                                   MF_PROFILE_Q = 1} mf_profile;

typedef struct mf_weights_info {
  int width, block, q;
  size_t rows, cols;
  float scale;
  int layout, profile;
} mf_weights_info;

// Encodes rows x cols finite values (row-major) as BSMF of the width 4, 6 or 8
// with blocks of 8, 16 or 32 values (cols % block == 0) into *out.
//
// Profile Q: `steps` are the steps D of the lattice, one byte per range (4, 8
// or 16 bytes for the widths 4, 6 and 8); with `steps` NULL the library fits
// the steps to the weights. `steps` is ignored for profile U.
MF_API mf_status mf_weights_encode_f32(const float* w, size_t rows, size_t cols,
                                       int width, int block, mf_layout layout,
                                       mf_profile profile, const uint8_t* steps,
                                       mf_weights** out);
MF_API mf_status mf_weights_encode_f64(const double* w, size_t rows,
                                       size_t cols, int width, int block,
                                       mf_layout layout, mf_profile profile,
                                       const uint8_t* steps, mf_weights** out);

// Loads a BSMF tensor from a copy of its bytes.
MF_API mf_status mf_weights_load(const void* bytes, size_t size,
                                 mf_weights** out);

// Returns the bytes of the tensor, valid until mf_weights_free, and their count
// in `size`.
MF_API const void* mf_weights_bytes(const mf_weights* w, size_t* size);

MF_API mf_status mf_weights_get_info(const mf_weights* w,
                                     mf_weights_info* info);

// Writes the values of the weights (rows x cols floats) into `out`.
MF_API mf_status mf_weights_decode(const mf_weights* w, float* out);

MF_API void mf_weights_free(mf_weights* w);

// ---------------------------------------------------------------------------
// Activations as tensors of the library: MF8-A and MF16-A, a scale byte per
// block of 32 values

typedef struct mf_acts mf_acts;

typedef enum mf_acts_format MF_ENUM_BASE(unsigned int){
    MF_ACTS_MF8A = 0, MF_ACTS_MF16A = 1} mf_acts_format;

typedef struct mf_acts_info {
  size_t rows, cols;
  int kx;
  int width;  // The bits of a code: 8 (MF8-A) or 16 (MF16-A).
} mf_acts_info;

// Encodes rows x cols values (cols % 32 == 0) as MF8-A or MF16-A. The exponent
// kx is the smallest that puts the smallest nonzero block at the scale byte 0.
MF_API mf_status mf_acts_encode_f32(const float* x, size_t rows, size_t cols,
                                    mf_acts_format format, mf_acts** out);
MF_API mf_status mf_acts_encode_f64(const double* x, size_t rows, size_t cols,
                                    mf_acts_format format, mf_acts** out);

// Encodes the values as MF8-A (MF16-A) with the given exponent kx, so a row is
// encoded the same in every batch.
MF_API mf_status mf_acts_encode_mf8a_f32(const float* x, size_t rows,
                                         size_t cols, int kx, mf_acts** out);
MF_API mf_status mf_acts_encode_mf16a_f32(const float* x, size_t rows,
                                          size_t cols, int kx, mf_acts** out);

MF_API mf_status mf_acts_load(const void* bytes, size_t size, mf_acts** out);
MF_API const void* mf_acts_bytes(const mf_acts* x, size_t* size);
MF_API mf_status mf_acts_get_info(const mf_acts* x, mf_acts_info* info);

// Writes the values of the activations (rows x cols floats) into `out`.
MF_API mf_status mf_acts_decode(const mf_acts* x, float* out);

MF_API void mf_acts_free(mf_acts* x);

// ---------------------------------------------------------------------------
// The product

typedef enum mf_output_format MF_ENUM_BASE(unsigned int){
    MF_OUT_MF16 = 0, MF_OUT_MF16A = 1} mf_output_format;

typedef enum mf_device MF_ENUM_BASE(unsigned int){MF_DEVICE_CPU = 0,
                                                  MF_DEVICE_CUDA = 1} mf_device;

// MF_KERNEL_REFERENCE is the scalar CPU kernel.
typedef enum mf_kernel MF_ENUM_BASE(unsigned int){
    MF_KERNEL_AUTO = 0, MF_KERNEL_REFERENCE = 1} mf_kernel;

// The destinations of a product of M weight rows and N activation rows. Every
// pointer may be NULL.
//   codes     MF16: M x N codes (index m N + n). MF16-A: N rows of
//             mf_mf16a_ystride(M) codes; the padding is written as zero.
//   scales    MF16-A: N rows of mf_mf16a_sstride(M) scale bytes.
//   values    the outputs as floats, N x M (token-major); exact, since every
//             MF16 and MF16-A value is a float.
//   exact_hi, exact_lo  the exact results acc Q (M x N) as the two's complement
//             halves of 128-bit integers.
typedef struct mf_output {
  mf_output_format format;
  int ko;  // The output scale 2^ko.
  uint16_t* codes;
  uint8_t* scales;
  float* values;
  int64_t* exact_hi;
  uint64_t* exact_lo;
} mf_output;

// The options of a call. A NULL pointer to the options means the CPU kernels.
typedef struct mf_options {
  mf_device device;
  mf_kernel kernel;
  // The CUDA device (MF_DEVICE_CUDA). The weights keep a copy on every device
  // they ran on.
  int cuda_device;
  // The cudaStream_t of the calls on MF-A tensors in memory of the caller
  // (NULL: the default stream).
  void* stream;
} mf_options;

// Computes Y = X W^T for tensors of the library into the destinations `y`.
MF_API mf_status mf_gemm(const mf_weights* w, const mf_acts* x,
                         const mf_output* y, const mf_options* options);

// Returns an output scale under which no output of the product saturates.
MF_API int mf_suggest_ko(const mf_weights* w, const mf_acts* x,
                         mf_output_format format);

// ---------------------------------------------------------------------------
// MF-A tensors in memory of the caller
//
// An MF-A tensor is the data of a layer as it is: the output of a product is
// the input of the next one. The tensor is its codes and its scale bytes (no
// header), in host memory for MF_DEVICE_CPU and in device memory for
// MF_DEVICE_CUDA. The calls below run on that device, on mf_options.stream,
// without a trip through the host. The conversions to and from floating-point
// types are casts, as between any two types.

typedef enum mf_dtype MF_ENUM_BASE(unsigned int){MF_F32 = 0, MF_F16 = 1,
                                                 MF_BF16 = 2} mf_dtype;

// An exponent that the call chooses from the data. The call then reads a result
// back and waits for its stream.
#define MF_AUTO (-2147483647 - 1)

// An MF-A tensor of rows x cols values of `width` bits (8: MF8-A, 16: MF16-A)
// with the exponent kx. A row of codes takes mf_acts_code_stride bytes and a
// row of scale bytes mf_acts_scale_stride bytes (16-byte rows, as in a tensor
// of mf_acts). The operands of a product have cols % 32 == 0.
typedef struct mf_acts_ref {
  void* codes;
  uint8_t* scales;
  size_t rows, cols;
  int width, kx;
} mf_acts_ref;

MF_API size_t mf_acts_code_stride(size_t cols, int width);
MF_API size_t mf_acts_scale_stride(size_t cols);

// Finds the exponent kx of the values (rows x cols of `type`, finite) that puts
// the smallest nonzero block at the scale byte 0: the one mf_acts_encode_*
// chooses.
MF_API mf_status mf_acts_find_exponent(const void* x, mf_dtype type,
                                       size_t rows, size_t cols, int width,
                                       const mf_options* options, int* kx);

// Casts rows x cols values of `type` into the tensor y. y->kx is the exponent,
// or MF_AUTO, then it is set. The bytes are those of the encoders of mf_acts.
MF_API mf_status mf_acts_from_values(const void* x, mf_dtype type,
                                     mf_acts_ref* y, const mf_options* options);

// Casts the tensor to rows x cols values of `type`.
MF_API mf_status mf_acts_to_values(const mf_acts_ref* x, mf_dtype type,
                                   void* out, const mf_options* options);

// Casts the weights to rows x cols values of `type`.
MF_API mf_status mf_weights_to_values(const mf_weights* w, mf_dtype type,
                                      void* out, const mf_options* options);

// Computes Y = X W^T: the exact product rounded once to MF16-A, into y
// (y->width 16, y->rows = x->rows, y->cols = the rows of w, buffers of the
// caller). The output scale 2^ko is the exponent y->kx of the result. With ko =
// MF_AUTO it is the one under which no output saturates (the bound of
// mf_suggest_ko), and the call reads the activations back and waits.
MF_API mf_status mf_linear(const mf_weights* w, const mf_acts_ref* x,
                           mf_acts_ref* y, int ko, const mf_options* options);

// Computes y = a + b and y = a b, elementwise: exact, rounded once into MF16-A
// (y->width 16, the shape of the operands, buffers of the caller) with the
// output scale 2^ko, which is y->kx. The operands are MF8-A or MF16-A in any
// pair; the exponents kx - h of the operands of mf_add differ by at most 64.
// With ko = MF_AUTO the scale is the one under which no result saturates, from
// the order of magnitude of the largest element of each operand (the call reads
// it back and waits); a given ko makes the call asynchronous.
MF_API mf_status mf_add(const mf_acts_ref* a, const mf_acts_ref* b,
                        mf_acts_ref* y, int ko, const mf_options* options);
MF_API mf_status mf_mul(const mf_acts_ref* a, const mf_acts_ref* b,
                        mf_acts_ref* y, int ko, const mf_options* options);

// ---------------------------------------------------------------------------
// The functions of a layer on MF-A tensors
//
// The activations, the normalisation and the division, computed on the
// integers of the elements with no trip through a floating-point type, the
// result rounded once into MF16-A: the same bits on the CPU and on a CUDA
// device. `y` is MF16-A of the shape of `x` (buffers of the caller), with the
// output scale 2^ko as its exponent y->kx. The operands are MF8-A or MF16-A in
// any pair. With ko = MF_AUTO the scale is the smallest under which no result
// saturates, from the results themselves (the call runs the function twice
// and waits); a given ko keeps the call asynchronous, unless `flags` is not
// NULL (the flags are read back, and the call waits).
//
//   flags   may be NULL; otherwise it receives, as a bit set, what the
//           function met: MF_FLAG_INVALID (an element outside the domain: the
//           logarithm or the root of a negative value, 0 / 0, a negative base
//           to a power), MF_FLAG_OVERFLOW (a result set to the largest value
//           of the output scale: the exponential beyond 2^14, a quotient by
//           zero, the reciprocal root of zero). An invalid element gives the
//           code 0.

// y = sigmoid(x), tanh(x), x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)) (GELU),
// 2^x, e^x, log2(x), sqrt(x), 1 / sqrt(x), x sigmoid(x) (SiLU): elementwise.
MF_API mf_status mf_sigmoid(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                            unsigned* flags, const mf_options* options);
MF_API mf_status mf_tanh(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);
MF_API mf_status mf_gelu(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);
MF_API mf_status mf_exp2(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);
MF_API mf_status mf_exp(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                        unsigned* flags, const mf_options* options);
MF_API mf_status mf_log2(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);
MF_API mf_status mf_sqrt(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);
MF_API mf_status mf_rsqrt(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                          unsigned* flags, const mf_options* options);
MF_API mf_status mf_silu(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                         unsigned* flags, const mf_options* options);

// y = x^y_exp and y = x / d, elementwise: the operands have the same shape.
MF_API mf_status mf_pow(const mf_acts_ref* x, const mf_acts_ref* y_exp,
                        mf_acts_ref* y, int ko, unsigned* flags,
                        const mf_options* options);
MF_API mf_status mf_div(const mf_acts_ref* x, const mf_acts_ref* d,
                        mf_acts_ref* y, int ko, unsigned* flags,
                        const mf_options* options);

// y = silu(gate) up in one chain (one rounding), the operands of one shape.
MF_API mf_status mf_swiglu(const mf_acts_ref* gate, const mf_acts_ref* up,
                           mf_acts_ref* y, int ko, unsigned* flags,
                           const mf_options* options);

// y = e^(x - max) / sum along every row of x (the softmax of a token over its
// features).
MF_API mf_status mf_softmax(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                            unsigned* flags, const mf_options* options);

// y = x gain / sqrt(mean of x^2 along the row + eps): `gain` is one row of the
// columns of x, eps = eps_mantissa 2^eps_exponent is positive.
MF_API mf_status mf_rmsnorm(const mf_acts_ref* x, const mf_acts_ref* gain,
                            uint32_t eps_mantissa, int eps_exponent,
                            mf_acts_ref* y, int ko, unsigned* flags,
                            const mf_options* options);

// ---------------------------------------------------------------------------
// MF tensors
//
// The general tensors of the core library (mf/core): one element format MF4,
// MF6, MF8 or MF16 in profile Q or U, a tensor exponent, and an optional
// multiplier per block of a row. A tensor is a weight or an activation: the
// product takes any two with the same number of columns (and the same block
// size), accumulates exactly and rounds once.
//
// A tensor lives in host memory. The quantizers and the conversions
// (mf_tensor_from_values, mf_tensor_to_values, mf_tensor_requantize) run on the
// CPU. The products (mf_tensor_gemm, mf_tensor_gemm_acts, mf_tensor_linear) run
// on the CPU or on a CUDA device, as `options` selects; the library copies a
// tensor to a device on its first product there. Everything on the CPU needs a
// CPU with AVX2 and FMA in a build that has the Intel kernels, and returns
// MF_ERROR_NOT_BUILT otherwise.

typedef struct mf_tensor mf_tensor;

// The element format of a tensor.
typedef enum mf_format MF_ENUM_BASE(int){
    MF_FORMAT_SAME = -1,  // The format of the first operand (mf_tensor_gemm).
    MF_FORMAT_MF4Q = 0,  MF_FORMAT_MF4U = 1, MF_FORMAT_MF6Q = 2,
    MF_FORMAT_MF6U = 3,  MF_FORMAT_MF8Q = 4, MF_FORMAT_MF8U = 5,
    MF_FORMAT_MF16Q = 6, MF_FORMAT_MF16U = 7} mf_format;

// The tensor exponent that mf_tensor_from_values chooses from the data.
#define MF_TENSOR_AUTO_SCALE 1000

// The flags of an operation, as a bit set: the first input was a NaN (the code
// is 0), a result saturated, a result was rounded, a nonzero result became
// zero.
#define MF_FLAG_INVALID 1
#define MF_FLAG_OVERFLOW 2
#define MF_FLAG_INEXACT 4
#define MF_FLAG_UNDERFLOW 8

typedef struct mf_tensor_info {
  size_t rows, cols;
  mf_format format;
  int scale;       // The tensor exponent, -160 .. 160.
  int block;       // The block size of the multipliers, 0 for none.
  unsigned flags;  // The flags of the operation that made the tensor.
} mf_tensor_info;

// Quantizes rows x cols values (row-major, `type`) into *out. `scale` is the
// tensor exponent -160 .. 160, or MF_TENSOR_AUTO_SCALE (the smallest exponent
// at which the largest value does not saturate; with blocks, the one of the
// largest block). `block` is 0 for a tensor with one exponent, or a multiple of
// 8: every block of that many values of a row then has its own multiplier (an
// MF16-U code). An infinity saturates and a NaN becomes the code 0; the flags
// say so.
MF_API mf_status mf_tensor_from_values(const void* values, mf_dtype type,
                                       size_t rows, size_t cols,
                                       mf_format format, int scale, int block,
                                       mf_tensor** out);

MF_API mf_status mf_tensor_get_info(const mf_tensor* t, mf_tensor_info* info);

// Writes the values of the tensor (rows x cols) as `type`. The value of an
// element (the code, the multiplier of its block and the exponent) is computed
// exactly and rounded to nearest even into float32, and from there into `type`.
MF_API mf_status mf_tensor_to_values(const mf_tensor* t, mf_dtype type,
                                     void* out);

// Converts the tensor to another format and exponent: the exact value, one
// rounding. The result has no blocks; `scale` is -160 .. 160.
MF_API mf_status mf_tensor_requantize(const mf_tensor* t, mf_format format,
                                      int scale, mf_tensor** out);

// The options of mf_tensor_gemm: D = Q(alpha A B^T + beta C).
typedef struct mf_tensor_gemm_options {
  mf_format format;   // The format of D (MF_FORMAT_SAME: that of A).
  int scale;          // The exponent of D, -160 .. 160.
  float alpha, beta;  // Finite coefficients.
} mf_tensor_gemm_options;

// Computes D = Q(alpha A B^T + beta C) into *out: A is M x K, B is N x K, C
// (optional, may be NULL) and D are M x N. The sum is exact, the rounding is
// one, to the nearest node of the format of D (ties toward the smaller
// magnitude, saturating). With `gemm_options` NULL: the format of A, the
// exponent 0, alpha = beta = 1. `options` selects the device (NULL: the CPU).
// On a CUDA device the tensors stay in host memory: the product copies them to
// the device (once for each device, the copy is kept with the tensor), computes
// there and copies the result back. The device computes D = Q(A B^T): `c` is
// NULL and alpha is 1, otherwise MF_ERROR_ARGUMENT; the block size of a tensor
// with blocks is a multiple of 32. The result is the same bits as on the CPU.
MF_API mf_status mf_tensor_gemm(const mf_tensor* a, const mf_tensor* b,
                                const mf_tensor* c,
                                const mf_tensor_gemm_options* gemm_options,
                                const mf_options* options, mf_tensor** out);

// Computes A B^T as MF16-A into `y`: A is M x K (M tokens), B is N x K (N
// features), `y` is an MF16-A tensor of M x N values (y->width 16, y->rows = M,
// y->cols = N) with its codes and scale bytes in the buffers of the caller,
// like the output of mf_linear: the exact sums, block multipliers included,
// rounded once to the nearest node of the output exponent ko (ties toward the
// smaller magnitude, saturating) with a scale byte per block of 32 features.
// ko is -4096 .. 4096 and is stored in y->kx; with ko = MF_AUTO it is the
// smallest one under which no output saturates (on a device this reads the sums
// and waits). The operands have the same cols and block size. `options`
// selects the device: the buffers of `y` are in host memory on the CPU and
// device pointers on a CUDA device, and the call is asynchronous on the stream
// there; the tensors stay in the library as in mf_tensor_gemm. The output of
// one product is the input of the next as it is.
MF_API mf_status mf_tensor_gemm_acts(const mf_tensor* a, const mf_tensor* b,
                                     mf_acts_ref* y, int ko,
                                     const mf_options* options);

// Computes Y = X W^T for the weights `w` (any MF tensor: MF4 .. MF16 in either
// profile, with or without blocks, rows x cols) and the MF-A activations `x`
// (x->rows x cols, cols % 32 == 0, the cols of w): the exact product rounded
// once to MF16-A into y (y->width 16, y->rows = x->rows, y->cols = the rows of
// w, buffers of the caller), as mf_linear does for BSMF weights. The output
// exponent is ko, which is stored in y->kx; with ko = MF_AUTO it is the
// smallest one under which no output saturates, found from the exact results.
// `options` selects the device. A tensor without blocks runs on the integer
// kernels of the CPU and of a CUDA device (the buffers of x and y are then
// device pointers); a tensor with blocks runs on the CPU, and on a CUDA device
// it is MF_ERROR_NOT_BUILT. The result is the same bits on every device and at
// any number of threads.
MF_API mf_status mf_tensor_linear(const mf_tensor* w, const mf_acts_ref* x,
                                  mf_acts_ref* y, int ko,
                                  const mf_options* options);

MF_API void mf_tensor_free(mf_tensor* t);

// ---------------------------------------------------------------------------
// The output formats and the rounding rules

MF_API size_t mf_mf16a_ystride(size_t M);
MF_API size_t mf_mf16a_sstride(size_t M);

// Writes the values of MF16 codes (M x N) as N x M floats.
MF_API mf_status mf_decode_mf16(const uint16_t* codes, size_t M, size_t N,
                                int ko, float* out);
MF_API mf_status mf_decode_mf16a(const uint16_t* codes, const uint8_t* scales,
                                 size_t M, size_t N, int ko, float* out);

// The rounding rules on the exact values num = (hi, lo), the 128-bit integer
// with the two's complement halves hi and lo:
//   mf_round_mf16      the MF16-U code of num 2^E
//   mf_round_mf16_div  the MF16-U code of num 2^E / mu, mu = 8 .. 15
//   mf_mf16a_scale_byte  the MF16-A scale byte of a block whose largest
//                      magnitude is P, against P 2^e3
//   mf_mf16a_encode    the MF16-A encoding of M x N exact values (index m N +
//   n) mf_output_scaling  the significand and the exponent (mt, E) of the
//   output
//                      scaling of a product
//   mf_rel_table       the 16 entries of the table T of the relative code for
//                      the range q = 1 .. 32
MF_API uint16_t mf_round_mf16(int64_t hi, uint64_t lo, int E);
MF_API uint16_t mf_round_mf16_div(int64_t hi, uint64_t lo, int E, uint32_t mu);
MF_API uint32_t mf_mf16a_scale_byte(uint64_t hi, uint64_t lo, int e3);
MF_API mf_status mf_mf16a_encode(const int64_t* hi, const uint64_t* lo,
                                 size_t M, size_t N, int E, uint16_t* codes,
                                 uint8_t* scales);
MF_API void mf_output_scaling(float t, int kx, int ko, int64_t* mt, int* E);
MF_API mf_status mf_rel_table(int q, int32_t* table);

// NOLINTEND(modernize-use-using, performance-enum-size)

#ifdef __cplusplus
}
#endif
#undef MF_ENUM_BASE

#endif  // MF_MF_H_
