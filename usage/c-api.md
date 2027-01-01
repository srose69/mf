# C API

The C interface of libmf is declared in `mf/mf.h`. It covers BSMF weights,
MF8-A and MF16-A activations, their encoders, the exact product
`Y = X W^T` rounded once to MF16-A (or to MF16), the operations on MF-A tensors
that live in the caller's memory, the general MF tensors of the core library
(MF4, MF6, MF8 and MF16 in profiles Q and U) with their exact product on the
CPU and on a CUDA device, and the rounding rules of the output formats.
The header is plain C99 and is wrapped in `extern "C"` for C++. The result of
every call is the same bits on every CPU, device, kernel and thread count.

The formats are described in [formats.md](formats.md). The C++ interface is in
[cpp.md](cpp.md), the CUDA types behind the device calls in [cuda.md](cuda.md),
the build in [build.md](build.md). The Python package ([python.md](python.md))
and `mf.torch` ([torch.md](torch.md)) call this interface.

## Linking

| Use | CMake | Library |
|---|---|---|
| shared library | `target_link_libraries(app PRIVATE mf::shared)` | `libmf.so.3` (soname `libmf.so.<major>`) |
| static library | `target_link_libraries(app PRIVATE mf::mf)` | `libmf.a` |

A C-only project can use `find_package(mf REQUIRED COMPONENTS shared)` and
link `mf::shared` with its C compiler. The shared library carries its runtime
dependencies; this component does not enable `CXX` or search for OpenMP or
the CUDA toolkit at configure time. Enable `CXX` in the project and use `COMPONENTS static` to link
`mf::mf`, whose interface includes the OpenMP and CUDA dependencies of the
archive when it was built with them. A program that calls functions from
`libm` links it separately. See [build.md](build.md#install-and-find_package).

## Conventions

- A function that can fail returns `mf_status`. `MF_OK` is 0.
- `mf_last_error()` returns the message of the last guarded call of the calling
  thread, or an empty string after a call that succeeded. The pointer stays valid
  until the next call of the library on the same thread. The functions that
  return no status (`mf_version`, `mf_has_cuda`, `mf_suggest_ko`, the strides,
  the rounding functions, `mf_*_bytes`, `mf_*_free`) do not touch the message.
- Sizes are `size_t` counts of elements, rows and columns. `rows` and `cols` of
  a tensor are positive; `cols` is at most 2^20 and `rows` of weights at most
  2^32 - 1.
- Floating-point inputs of the BSMF and MF-A encoders must be finite. A NaN or
  an infinity is an error there; `mf_tensor_from_values` instead encodes it and
  sets tensor flags (see [MF tensors](#mf-tensors)).
- The library keeps no pointer that the caller passes in. Every buffer is read or
  written during the call and stays the caller's; the objects (`mf_weights`,
  `mf_acts`) own copies of what they hold. A device call that is asynchronous
  needs its buffers alive until the stream has finished (see
  [Devices and streams](#devices-and-streams)).
- Buffer sizes are not checked. An output buffer that is too small is a memory
  error of the caller.

### Status codes

| Code | Value | Raised when |
|---|---|---|
| `MF_OK` | 0 | the call succeeded |
| `MF_ERROR_ARGUMENT` | 1 | a required pointer is NULL; an enum is out of range; the shape is one the call does not take (width not 4, 6 or 8; block not 8, 16 or 32, or not dividing `cols`; zero `rows` or `cols`; `cols` of an activation tensor not a multiple of 32; operands that differ in `cols` or shape; an output tensor of the wrong width or shape); an input value is not finite; an exponent is outside its documented range; the exponents of the operands of `mf_add` differ by more than 64; the profile-Q steps contain a 0 or a lattice integer above the limit of the width (127 for width 4, 1440 for widths 6 and 8); the reference kernel is requested on CUDA |
| `MF_ERROR_FORMAT` | 2 | `mf_weights_load` or `mf_acts_load` got bytes that are not a valid tensor: wrong magic, bad header field, truncated data, invalid step table, an unsupported width, block or layout |
| `MF_ERROR_NOT_BUILT` | 3 | the BSMF weight or MF-A activation format is absent from this build (`MF_WEIGHTS` / `MF_ACTS`); the requested CUDA path is unavailable, including a CPU-only build; or an MF tensor operation requires AVX2 and FMA on the running CPU |
| `MF_ERROR_CUDA` | 4 | the CUDA runtime reported an error (an invalid device ordinal, out of device memory, a launch error), or the device has compute capability below 6.1 |
| `MF_ERROR_MEMORY` | 5 | a host allocation failed |
| `MF_ERROR_INTERNAL` | 6 | any other exception inside the library |

`MF_WEIGHTS` restricts BSMF product kernels only. `MF_WEIGHTS=none` keeps
the MFW linear kernels for every weight width (4, 6, 8, 16) and both profiles;
`MF_ACTS` still restricts their activation inputs. The core MF tensor formats
are not disabled by either option. See the
[format availability matrix](cpp.md#format-availability).

## Version and features

| Function | Returns |
|---|---|
| `const char* mf_version(void)` | the version of the library as a string, `"3.1.0"`; the pointer is static |
| `int mf_has_cuda(void)` | 1 if the library contains the CUDA kernels and at least one visible device has compute capability 6.1 or newer, otherwise 0 |

`mf_has_cuda` honours `CUDA_VISIBLE_DEVICES`. `mf_options.cuda_device` selects
the device used by a call. Both `<mf/mf.h>` and `<mf/base.hpp>` expose
`MF_VERSION_MAJOR`, `MF_VERSION_MINOR`, `MF_VERSION_PATCH` and
`MF_VERSION_STRING` for the headers used to compile the application.
`mf_version()` reports the version of the loaded library.

## Enumerations

| Type | Values |
|---|---|
| `mf_layout` | `MF_LAYOUT_LANE` (0), `MF_LAYOUT_DWORD` (1) |
| `mf_profile` | `MF_PROFILE_U` (0), `MF_PROFILE_Q` (1) |
| `mf_acts_format` | `MF_ACTS_MF8A` (0), `MF_ACTS_MF16A` (1) |
| `mf_output_format` | `MF_OUT_MF16` (0), `MF_OUT_MF16A` (1) |
| `mf_device` | `MF_DEVICE_CPU` (0), `MF_DEVICE_CUDA` (1) |
| `mf_kernel` | `MF_KERNEL_AUTO` (0), `MF_KERNEL_REFERENCE` (1) |
| `mf_dtype` | `MF_F32` (0), `MF_F16` (1), `MF_BF16` (2) |

`MF_AUTO` is the constant `INT_MIN`. Where an exponent is expected, it asks the
call to choose the exponent from the data (see below).

**Layout.** The layout is the order of the element words inside a BSMF tensor.
The AVX2 CPU kernels read `MF_LAYOUT_DWORD`; the CUDA kernels read
`MF_LAYOUT_LANE`. A tensor in the other layout is correct everywhere: on a
device it is permuted once on upload, on the CPU it runs on the scalar
kernel. Choose the layout of the processor that runs most.

**Profile.** Profile U has a fixed lattice and no table. Profile Q carries a
table of steps in the header (4, 8 or 16 bytes for the widths 4, 6 and 8). With
`steps` NULL the encoder fits the table to the weights. The length of `steps`
is not passed, so it is not checked: give exactly the 4, 8 or 16 bytes of the
width.

**Reference kernel.** `MF_KERNEL_REFERENCE` selects the scalar CPU kernel. It
gives the same bits as the others and is for checking.

## Weights

`mf_weights` is an opaque object that owns a copy of the bytes of one BSMF
tensor and, per CUDA device it ran on, a device copy.

```c
mf_status mf_weights_encode_f32(const float* w, size_t rows, size_t cols,
                                int width, int block, mf_layout layout,
                                mf_profile profile, const uint8_t* steps,
                                mf_weights** out);
mf_status mf_weights_encode_f64(const double* w, size_t rows,
                                size_t cols, int width, int block,
                                mf_layout layout, mf_profile profile,
                                const uint8_t* steps, mf_weights** out);
mf_status mf_weights_load(const void* bytes, size_t size,
                          mf_weights** out);
const void* mf_weights_bytes(const mf_weights* w, size_t* size);
mf_status mf_weights_get_info(const mf_weights* w,
                              mf_weights_info* info);
mf_status mf_weights_decode(const mf_weights* w, float* out);
void mf_weights_free(mf_weights* w);
```

| Function | Meaning |
|---|---|
| `mf_weights_encode_f32`, `mf_weights_encode_f64` | encode `rows x cols` row-major finite values as BSMF of `width` 4, 6 or 8 with blocks of `block` 8, 16 or 32 values (`cols % block == 0`) into a new object `*out` |
| `mf_weights_load` | parse the BSMF bytes in `bytes[size]`; the bytes are copied; `MF_ERROR_FORMAT` if they are not a valid tensor |
| `mf_weights_bytes` | the bytes of the tensor and their count in `*size` (`size` may be NULL); valid until `mf_weights_free`; NULL for a NULL object |
| `mf_weights_get_info` | fill an `mf_weights_info` |
| `mf_weights_decode` | write the `rows x cols` values as floats, row-major |
| `mf_weights_to_values` | the same into a buffer of `mf_dtype` on the device of the options (see below) |
| `mf_weights_free` | release the object and its device copies; NULL is accepted |

`mf_weights_info` fields: `width`, `block`, `q` (the range of the relative code,
1 to 32), `rows`, `cols`, `scale` (the tensor scale `t`, a float), `layout`,
`profile` (as the enumerations above).

The encoder rounds every element to the nearest node of its lattice, ties toward
the smaller magnitude. The row scale puts the largest block of a row on the top
node, and the range `q` and the relative code of every block are chosen for the
smallest squared error. With profile Q and no steps the table is found by a
deterministic search on a sample of at most 32 rows and 512 columns. The header,
the tensor scale and the steps equal those of the Python reference encoder in
`tests/reference`; the row codes are its rule's or one or two steps from it where
that lowers the error; the squared error is within a tolerance of the
reference's ([formats.md](formats.md#encoder)).

`mf_weights_decode` computes `K * T` as an integer and
`scale = double(Q) * double(t) / 256`, then `double(K * T) * scale` in double,
and converts to float32, ties to even. The scale is exact in double; the final
multiplication can round there before the float32 cast. See
[Conversion to float](formats.md#conversion-to-float) for the same arithmetic
on the CPU and on CUDA.

This is decoding BSMF weights into ordinary floating-point values, not the
product path. The double intermediates avoid premature float32 roundings.
`mf_gemm` and `mf_linear` read packed MF weights and compute their products
with integer arithmetic; they do not use this decoder or its double arithmetic.

The bytes are the serialisation of the weights: save them and load them later
with `mf_weights_load`. An object created by `mf_weights_load` and one created by
`mf_weights_encode_*` behave the same.

## Activations as library tensors

`mf_acts` is an opaque object that owns the bytes of an MF8-A or MF16-A tensor
with a 16-byte header (rows, columns, exponent `kx`, width).

```c
mf_status mf_acts_encode_f32(const float* x, size_t rows, size_t cols,
                             mf_acts_format format, mf_acts** out);
mf_status mf_acts_encode_f64(const double* x, size_t rows, size_t cols,
                             mf_acts_format format, mf_acts** out);
mf_status mf_acts_encode_mf8a_f32(const float* x, size_t rows,
                                  size_t cols, int kx, mf_acts** out);
mf_status mf_acts_encode_mf16a_f32(const float* x, size_t rows,
                                   size_t cols, int kx, mf_acts** out);
mf_status mf_acts_load(const void* bytes, size_t size, mf_acts** out);
const void* mf_acts_bytes(const mf_acts* x, size_t* size);
mf_status mf_acts_get_info(const mf_acts* x, mf_acts_info* info);
mf_status mf_acts_decode(const mf_acts* x, float* out);
void mf_acts_free(mf_acts* x);
```

| Function | Meaning |
|---|---|
| `mf_acts_encode_f32`, `mf_acts_encode_f64` | encode `rows x cols` finite values (`cols % 32 == 0`) as MF8-A or MF16-A; the exponent `kx` is the smallest that puts the smallest nonzero block at scale byte 0 (0 for an all-zero tensor) |
| `mf_acts_encode_mf8a_f32`, `mf_acts_encode_mf16a_f32` | the same with a given `kx` |
| `mf_acts_load`, `mf_acts_bytes`, `mf_acts_free` | as for weights; `MF_ERROR_FORMAT` for bytes that are not a valid tensor |
| `mf_acts_get_info` | fill an `mf_acts_info`: `rows`, `cols`, `kx`, `width` (8 or 16) |
| `mf_acts_decode` | write the `rows x cols` values as floats; exact, every MF-A value is a float |

With the automatic exponent the encoding of a block depends on the whole tensor.
With a given `kx` a block depends on its own values only, so a row is encoded
the same in every batch. Blocks below the first scale take scale byte 0, and
blocks above the largest scale saturate.

MF16-A codes and scale bytes follow the rule of the MF16-A output of a product,
so the output of a layer, read as activations, is its own encoding.

## The product on library tensors

```c
mf_status mf_gemm(const mf_weights* w, const mf_acts* x, const mf_output* y,
                  const mf_options* options);
int mf_suggest_ko(const mf_weights* w, const mf_acts* x, mf_output_format format);
```

`mf_gemm` computes all dot products of the `M` rows of `w` with the `N` rows of
`x` exactly (128-bit integer sums) and rounds each once. `w` and `x` must have
the same `cols`.

### `mf_output`

| Field | Meaning |
|---|---|
| `format` | `MF_OUT_MF16` or `MF_OUT_MF16A` |
| `ko` | the fixed output exponent, −32768 through 32767. The scale is 2^ko |
| `codes` | MF16: `M x N` codes, index `m * N + n`. MF16-A: `N` rows of `mf_mf16a_ystride(M)` codes, index `n * mf_mf16a_ystride(M) + m`; each row's padding is zero |
| `scales` | MF16-A only: `N` rows of `mf_mf16a_sstride(M)` scale bytes, one per block of 32 outputs; the padding is written as zero |
| `values` | the outputs as floats, `N x M`, token-major (`values[n * M + m]`); exact, because every MF16 and MF16-A value is a float |
| `exact_hi`, `exact_lo` | the exact results `acc * Q` (`M x N`, index `m * N + n`) as the high (signed) and low (unsigned) 64 bits of a two's complement 128-bit integer; either may be NULL |

Every pointer may be NULL. A destination that is NULL is not written. The
output scale `ko` is the caller's: a result that does not fit saturates at the
largest node of the format. `mf_suggest_ko` returns an exponent under which no
output can saturate, from the bound `|y| <= max|w| * max_n sum_k |x_nk|`. The
bound is safe, so real outputs usually lie well below it. It returns 0 for a
NULL argument, for an error, and for a product whose bound is zero. The
exponent is for the `format` argument; the MF16 and MF16-A outputs differ in
their largest value.

One output for feature `m` and token `n` therefore has different offsets
depending on the destination. MF16 codes and both exact halves are
feature-major. MF16-A codes and decoded floats are token-major. Only the
MF16-A code rows use the padded stride.

### `mf_options`

| Field | Meaning |
|---|---|
| `device` | `MF_DEVICE_CPU` or `MF_DEVICE_CUDA` |
| `kernel` | `MF_KERNEL_AUTO` or `MF_KERNEL_REFERENCE` (CPU only) |
| `cuda_device` | the CUDA device ordinal for `MF_DEVICE_CUDA` |
| `stream` | a `cudaStream_t` (as `void*`) for the calls on tensors in the caller's memory; NULL is the default stream |

A NULL pointer to options is the CPU with `MF_KERNEL_AUTO`. `mf_gemm` ignores
`stream`.

### What runs

On the CPU, `MF_KERNEL_AUTO` runs the AVX2 kernel when the weights are in
`MF_LAYOUT_DWORD`, of profile U or Q, with `cols % 32 == 0`, and the processor
has AVX2 and FMA (checked at run time). Everything else, including the layout
`MF_LAYOUT_LANE`, runs on the scalar kernel. The kernels use OpenMP threads;
`OMP_NUM_THREADS` sets their number. The result is the same bits for every
choice.

On CUDA, the weights are uploaded to the device on the first call and the copy
stays in the `mf_weights` object, one per device. The activations are decoded on
the host and uploaded on every call. The call synchronizes the whole device,
downloads the requested destinations, and restores the caller's current device.
A weight format or an activation format that is not in the build gives
`MF_ERROR_NOT_BUILT`.

## MF-A tensors in the caller's memory

The calls of this section work on tensors that stay in the caller's buffers: the
output of one layer is the input of the next with no copy. A tensor is its codes
and its scale bytes, with no header, in host memory when the options select the
CPU and in **device memory** when they select CUDA. The library does not check
which kind of memory a pointer is in.

```c
typedef struct mf_acts_ref {
  void* codes;
  uint8_t* scales;
  size_t rows, cols;
  int width, kx;
} mf_acts_ref;
```

```c
size_t mf_acts_code_stride(size_t cols, int width);
size_t mf_acts_scale_stride(size_t cols);
mf_status mf_acts_find_exponent(const void* x, mf_dtype type,
                                size_t rows, size_t cols, int width,
                                const mf_options* options, int* kx);
mf_status mf_acts_from_values(const void* x, mf_dtype type,
                              mf_acts_ref* y, const mf_options* options);
mf_status mf_acts_to_values(const mf_acts_ref* x, mf_dtype type,
                            void* out, const mf_options* options);
mf_status mf_weights_to_values(const mf_weights* w, mf_dtype type,
                               void* out, const mf_options* options);
mf_status mf_linear(const mf_weights* w, const mf_acts_ref* x,
                    mf_acts_ref* y, int ko, const mf_options* options);
mf_status mf_add(const mf_acts_ref* a, const mf_acts_ref* b,
                 mf_acts_ref* y, int ko, const mf_options* options);
mf_status mf_mul(const mf_acts_ref* a, const mf_acts_ref* b,
                 mf_acts_ref* y, int ko, const mf_options* options);
```

| Field | Meaning |
|---|---|
| `codes` | `rows` rows of `mf_acts_code_stride(cols, width)` bytes |
| `scales` | `rows` rows of `mf_acts_scale_stride(cols)` bytes, one per block of 32 values |
| `width` | 8 (MF8-A) or 16 (MF16-A) |
| `kx` | the exponent of the tensor |

An input `kx` in `mf_acts_ref`, and an explicit `ko` in `mf_linear`,
`mf_add`, `mf_mul` and the layer functions, must be in −32768 through 32767.
These operations also accept `MF_AUTO` for `ko`. The product entry points
`mf_tensor_gemm_acts` and `mf_tensor_linear` have a separate explicit `ko`
range of −4096 through 4096.

The rows are 16-byte aligned in size: the row strides are the sizes rounded up to
a multiple of 16. The operands of a product, and the tensors to encode, have
`cols % 32 == 0` and at most 2^20 columns. A tensor to decode may have any
number of columns; the last block is partial, as in the output of a product.

| Function | Meaning |
|---|---|
| `mf_acts_code_stride(cols, width)`, `mf_acts_scale_stride(cols)` | the strides in bytes |
| `mf_acts_find_exponent` | the exponent `kx` that the encoders choose for `rows x cols` values of `mf_dtype`, `width` 8 or 16 (non-finite input is an error) |
| `mf_acts_from_values` | cast `rows x cols` values of `mf_dtype` into the tensor `y`; `y->kx` is the exponent, or `MF_AUTO`, then it is found and stored in `y->kx`. The bytes equal those of `mf_acts_encode_*` |
| `mf_acts_to_values` | cast the tensor into `rows x cols` values of `mf_dtype`, row-major |
| `mf_weights_to_values` | the same for weights, on the device of the options |
| `mf_linear` | `Y = X W^T`, exact, rounded once to MF16-A into `y` |
| `mf_add`, `mf_mul` | `y = a + b`, `y = a * b`, elementwise, exact, rounded once to MF16-A |
| `mf_sigmoid`, `mf_silu`, `mf_swiglu`, `mf_tanh`, `mf_gelu`, `mf_exp2`, `mf_exp`, `mf_log2`, `mf_sqrt`, `mf_rsqrt`, `mf_pow`, `mf_div`, `mf_softmax`, `mf_rmsnorm` | [the functions of a layer](#the-functions-of-a-layer) |

Casts to `MF_F32` are exact. Casts to `MF_F16` and `MF_BF16` round to nearest,
ties to even; a value outside the range of `MF_F16` becomes an infinity.

### `mf_linear`

`y` is an MF16-A tensor of `x->rows x (rows of w)` values with its own buffers
(`y->width` 16). The call sets `y->kx` to the output exponent `ko`. The output
value is the exact sum rounded once to the nearest node, ties toward the smaller
magnitude, saturating at the largest node. With `ko == MF_AUTO` the exponent is
the one under which no output saturates (the bound of `mf_suggest_ko` for the
MF16-A output); it is stored in `y->kx`. The bound of the weights is computed
once per `mf_weights` object. With `MF_AUTO` the call reads the activations back
and waits for the stream, and a given `ko` keeps the call asynchronous.

The output of `mf_linear` is a valid operand of the next `mf_linear`, `mf_add`
or `mf_mul` as it is, provided that its number of columns (the rows of `w`) is a
multiple of 32.

### `mf_add` and `mf_mul`

The operands `a` and `b` and the result `y` have the same `rows x cols`. The
operands are MF8-A or MF16-A in any pair; `y` is MF16-A. The value of an element
is an integer times a power of two with the exponent `kx - h` of its block, where
`h` is 5 for MF8-A and 16 for MF16-A. For `mf_add` the exponents `kx - h` of the
two operands must differ by at most 64. `mf_mul` has no such limit. With
`ko == MF_AUTO` the output exponent is derived from the order of magnitude of the
largest element of each operand and clamped to the 16-bit range. CUDA waits
for the peak readback. A given `ko` skips this readback. `y->kx` is set to
the exponent used.

### The functions of a layer

```c
mf_status mf_sigmoid(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                     unsigned* flags, const mf_options* options);
mf_status mf_tanh(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_gelu(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_exp2(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_exp(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                 unsigned* flags, const mf_options* options);
mf_status mf_log2(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_sqrt(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_rsqrt(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                   unsigned* flags, const mf_options* options);
mf_status mf_silu(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                  unsigned* flags, const mf_options* options);
mf_status mf_pow(const mf_acts_ref* x, const mf_acts_ref* y_exp,
                 mf_acts_ref* y, int ko, unsigned* flags,
                 const mf_options* options);
mf_status mf_div(const mf_acts_ref* x, const mf_acts_ref* d,
                 mf_acts_ref* y, int ko, unsigned* flags,
                 const mf_options* options);
mf_status mf_swiglu(const mf_acts_ref* gate, const mf_acts_ref* up,
                    mf_acts_ref* y, int ko, unsigned* flags,
                    const mf_options* options);
mf_status mf_softmax(const mf_acts_ref* x, mf_acts_ref* y, int ko,
                     unsigned* flags, const mf_options* options);
mf_status mf_rmsnorm(const mf_acts_ref* x, const mf_acts_ref* gain,
                     uint32_t eps_mantissa, int eps_exponent,
                     mf_acts_ref* y, int ko, unsigned* flags,
                     const mf_options* options);
```

| call | result |
|---|---|
| `mf_sigmoid`, `mf_tanh` | sigmoid(x), tanh(x) |
| `mf_silu` | x sigmoid(x) |
| `mf_swiglu` | silu(gate) up, one rounding |
| `mf_gelu` | GELU in the tanh form, x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)) |
| `mf_exp2`, `mf_exp`, `mf_log2` | 2^x, e^x, log2(x) |
| `mf_sqrt`, `mf_rsqrt` | sqrt(x), 1 / sqrt(x) |
| `mf_pow`, `mf_div` | x^x2, x / x2 (the signature of `mf_swiglu`) |
| `mf_softmax` | the softmax of every row |
| `mf_rmsnorm` | x gain / sqrt(mean of x^2 along the row + eps); `gain` is one row, eps = `eps_mantissa` 2^`eps_exponent` > 0 |

The operands are MF8-A or MF16-A in any pair, with the same `rows x cols`
(`cols % 32 == 0`); `y` is MF16-A of that shape. The result is the same bits on
the CPU and on CUDA. With `ko == MF_AUTO` the output exponent is the one under
which no result saturates; the function then runs twice and waits for the
stream on CUDA. `flags` may be NULL; otherwise it receives `MF_FLAG_INVALID` (an element
outside the domain, its result is 0) and `MF_FLAG_OVERFLOW` (a result set to the
largest value), and CUDA waits to copy the flags to the host. `mf_rmsnorm`
writes zero to `flags` on the host without a device readback.

```c
mf_options cuda = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0, stream};
mf_swiglu(&gate, &up, &y, ko, NULL, &cuda); /* device buffers, asynchronous */
```

## MF tensors

`mf_tensor` is the general tensor of the core library ([formats.md](formats.md#general-mf-tensors)):
one element format, a tensor exponent, and optionally a multiplier per block of
a row. It can be a weight or an activation, and the product takes any two of
them. The library owns the object; the values are copied in and out. The
quantizers and the conversions (`mf_tensor_from_values`, `mf_tensor_to_values`,
`mf_tensor_requantize`) take host pointers and run on the CPU. The products
`mf_tensor_gemm`, `mf_tensor_gemm_acts` and `mf_tensor_linear` take
`mf_options` and run on the CPU or on a CUDA device (see below).
MF8-A and MF16-A are a different tensor type (`mf_acts` and `mf_acts_ref`,
above): their scale is a byte per block of 32. Their product with BSMF weights
is `mf_linear`, and their product with an `mf_tensor` is `mf_tensor_linear`.

In a build with AVX2/FMA MF tensor support, the runtime CPU check applies to
`mf_tensor_from_values`, `mf_tensor_to_values`, `mf_tensor_requantize` and all
three MF tensor products, for either block mode. CUDA products also use host
preparation in this build. These calls return `MF_ERROR_NOT_BUILT` if the
required instructions are missing. `mf_tensor_get_info` and `mf_tensor_free`
have no such check. The BSMF entries `mf_gemm` and `mf_linear` can dispatch to
the scalar CPU kernel.

`mf_format` names the eight formats `MF_FORMAT_MF4Q`, `MF_FORMAT_MF4U`,
`MF_FORMAT_MF6Q`, `MF_FORMAT_MF6U`, `MF_FORMAT_MF8Q`, `MF_FORMAT_MF8U`,
`MF_FORMAT_MF16Q` and `MF_FORMAT_MF16U`; `MF_FORMAT_SAME` is accepted only as
the output format of a product and means the format of the first operand.

```c
mf_status mf_tensor_from_values(const void* values, mf_dtype type,
                                size_t rows, size_t cols,
                                mf_format format, int scale, int block,
                                mf_tensor** out);
mf_status mf_tensor_get_info(const mf_tensor* t, mf_tensor_info* info);
mf_status mf_tensor_to_values(const mf_tensor* t, mf_dtype type,
                              void* out);
mf_status mf_tensor_requantize(const mf_tensor* t, mf_format format,
                               int scale, mf_tensor** out);
mf_status mf_tensor_gemm(const mf_tensor* a, const mf_tensor* b,
                         const mf_tensor* c,
                         const mf_tensor_gemm_options* gemm_options,
                         const mf_options* options, mf_tensor** out);
mf_status mf_tensor_gemm_acts(const mf_tensor* a, const mf_tensor* b,
                              mf_acts_ref* y, int ko,
                              const mf_options* options);
mf_status mf_tensor_linear(const mf_tensor* w, const mf_acts_ref* x,
                           mf_acts_ref* y, int ko,
                           const mf_options* options);
void mf_tensor_free(mf_tensor* t);
```

| Call | What it does |
|---|---|
| `mf_tensor_from_values` | quantize `rows x cols` values of `mf_dtype` into a tensor of a format, an exponent and a block size |
| `mf_tensor_get_info` | fill an `mf_tensor_info`: `rows`, `cols`, `format`, `scale`, `block`, `flags` |
| `mf_tensor_to_values` | write the values as `mf_dtype`, row-major |
| `mf_tensor_requantize` | convert to another format and exponent, without blocks |
| `mf_tensor_gemm` | `D = Q(alpha A B^T + beta C)` into a new tensor, on the CPU or on a CUDA device |
| `mf_tensor_gemm_acts` | `A B^T` of two tensors into an MF16-A tensor of the caller, on the CPU or on a CUDA device |
| `mf_tensor_linear` | `Y = X W^T` of MF-A activations `X` and an `mf_tensor` `W`, exact, rounded once to MF16-A |
| `mf_tensor_free` | release the tensor; NULL is accepted |

- **Quantizing.** `scale` is the tensor exponent from -160 to 160, or
  `MF_TENSOR_AUTO_SCALE`: the smallest exponent at which the largest value does
  not saturate (with blocks, the one of the largest block). `block` is 0 for one
  exponent per tensor, or a multiple of 8: every block of that many values in a
  row then has an MF16-U multiplier. Elements round to the nearest node, ties
  toward the smaller magnitude, saturating. `rows` and `cols` are positive.
  An infinity
  saturates to the largest code and a NaN becomes the code 0; the flags of the
  tensor say so (`MF_FLAG_OVERFLOW`, `MF_FLAG_INVALID`). Unblocked quantizing
  also reports `MF_FLAG_INEXACT` for an inexact rounding and
  `MF_FLAG_UNDERFLOW` for a nonzero value that became zero, retaining its sign.
- **Values.** The value of an element is the code, the multiplier of its block
  and the exponent, computed exactly and rounded to nearest even into float32,
  and from there into `MF_F16` or `MF_BF16`.
- **Product.** `A` is `M x K`, `B` is `N x K`, `C` (optional, may be NULL) and
  `D` are `M x N`. The columns must be equal and the block sizes equal (both
  unblocked or both of the same block size). The sum is exact, with the block
  multipliers, and rounded once into the format of `D` at the exponent
  `gemm_options->scale`: to the nearest node, ties toward the smaller
  magnitude, saturating. With `gemm_options` NULL the format of `A`, the
  exponent 0 and `alpha = beta = 1` are used. `alpha` and `beta` are finite
  floats; `beta` multiplies `C` when there is one. The flags of the result
  tensor report saturation and inexact roundings.
- **Product as MF16-A.** `mf_tensor_gemm_acts(a, b, y, ko, options)` computes
  `A B^T` into an MF16-A tensor `y`, as `mf_linear` does for BSMF weights: `A`
  is `M x K` (the tokens), `B` is `N x K` (the features), `y` is
  `y->rows = M` by `y->cols = N` values with its own buffers (`y->width` 16, the
  rows of codes and of scale bytes of `mf_acts_code_stride` and
  `mf_acts_scale_stride`). The sum is exact, block multipliers included, and
  rounded once to the nearest node of the output exponent `ko` with a scale
  byte per block of 32 features: ties toward the smaller magnitude,
  saturating. `ko` (-4096 .. 4096, stored in `y->kx`) can be `MF_AUTO`: the
  smallest exponent at which no output saturates. The operands have the same
  `cols` and the same block size. `y` is the input of the next product as it
  is: this is the way a result leaves the library, the values of a result are
  `mf_acts_to_values`.
- **The device of a product.** `options` (NULL: the CPU) of `mf_tensor_gemm` and
  `mf_tensor_gemm_acts` selects `MF_DEVICE_CUDA`, `cuda_device` and `stream`.
  The tensors stay in the library: the product copies the operands to the
  device at its first product there and keeps the copy until `mf_tensor_free`,
  so a weight tensor is uploaded once. `mf_tensor_gemm` returns its tensor in
  host memory and waits for the stream. The buffers of `y` of
  `mf_tensor_gemm_acts` are device pointers on a CUDA device (a host pointer is
  not detected and faults there) and the call is asynchronous on the stream;
  with `MF_AUTO` it reads the largest sum back and waits. The exact sums use
  the [stream workspace](#devices-and-streams). The
  result is the same bits as on the CPU. A device does not take `C` or an
  `alpha` other than 1 (`MF_ERROR_ARGUMENT`); the block size of a tensor with
  blocks is a multiple of 32 on a device (8 and 16 run on the CPU only);
  `MF_KERNEL_REFERENCE` is the CPU kernel. A build without CUDA returns
  `MF_ERROR_NOT_BUILT`.

- **Activations times a tensor.** `mf_tensor_linear(w, x, y, ko, options)` is
  `mf_linear` for weights of any MF format. `x` is an MF-A tensor with
  `cols % 32 == 0` and the `cols` of `w`; `y` is an MF16-A tensor of
  `x->rows x (rows of w)` values with its own buffers, as for `mf_linear`. The
  weights may have blocks of any multiple of 8. The sum is exact (the scale
  byte of every activation block and the multiplier of every weight block
  included) and rounded once to MF16-A at the output exponent `ko`, which is
  stored in `y->kx`; the bytes equal those of the MF16-A encoding of the exact
  sums. With `ko == MF_AUTO`, weights with blocks choose the exponent from
  the exact sums. Weights without blocks use the operand bound, as `mf_linear`
  does. An explicit `ko` is -4096 .. 4096.
  - **Weights without blocks** (`block` 0) run on the integer kernels, on the
    CPU (AVX2) and on a CUDA device. The first call makes the bytes the kernels
    read (the layout of the device or of the CPU) and keeps them with the
    tensor, for each layout and each CUDA device that ran a product, until
    `mf_tensor_free`; later calls reuse them. Both profiles of all four widths
    are kernels. The result is the same bits on the CPU, on every device and at
    any thread count.
  - **Weights with blocks** run on the CPU in an integer loop over the
    decoded lattice integers. The entry still checks the CPU features of the
    library build. On a CUDA device it returns `MF_ERROR_NOT_BUILT`.
  - **A CUDA device.** `options->device = MF_DEVICE_CUDA` selects
    `options->cuda_device` and `options->stream`. The buffers of `x` and `y`
    are then device pointers and the call is asynchronous on the stream; with
    `ko == MF_AUTO` it also reads the activations back and waits. A host
    pointer there is not detected and faults on the device. Without CUDA in the
    build the call returns `MF_ERROR_NOT_BUILT`.

An invalid argument (NULL, an unknown format or type, an exponent outside
-160 .. 160, a block that is not a multiple of 8, zero `rows` or `cols`,
operands with different `cols` or block sizes) is `MF_ERROR_ARGUMENT`, and no
object is returned. The results are the same bits at any thread count. The
calls that take `const mf_tensor*` may run concurrently from several threads on
the same tensors: the copies for the kernels and for the devices are made under
a lock, once. Do not free a tensor while a call uses it.

Two tensors without blocks, a product as MF16-A, and the same weights against
MF16-A activations:

```c
#include <stdio.h>
#include <stdlib.h>
#include <mf/mf.h>

static void check(mf_status s) {
  if (s != MF_OK) {
    fprintf(stderr, "mf: %s\n", mf_last_error());
    exit(1);
  }
}

int main(void) {
  enum { T = 3, F = 64, K = 128 };  /* tokens, features, row length */
  float W[F * K], X[T * K], Y[T * F];
  for (int i = 0; i < F * K; ++i) W[i] = (float)((i * 37) % 101 - 50) / 50.0f;
  for (int i = 0; i < T * K; ++i) X[i] = (float)((i * 11) % 67 - 33) / 33.0f;

  /* MF8 of profile Q for the weights, MF8 of profile U for the tokens; the
     tensor exponent is chosen from the data. */
  mf_tensor *w = NULL, *x = NULL;
  check(mf_tensor_from_values(W, MF_F32, F, K, MF_FORMAT_MF8Q,
                              MF_TENSOR_AUTO_SCALE, 0, &w));
  check(mf_tensor_from_values(X, MF_F32, T, K, MF_FORMAT_MF8U,
                              MF_TENSOR_AUTO_SCALE, 0, &x));

  /* Y = X W^T as MF16-A in the buffers of the caller; ko is chosen. */
  mf_acts_ref y = {malloc(T * mf_acts_code_stride(F, 16)),
                   malloc(T * mf_acts_scale_stride(F)), T, F, 16, 0};
  check(mf_tensor_gemm_acts(x, w, &y, MF_AUTO, NULL));
  check(mf_acts_to_values(&y, MF_F32, Y, NULL));
  printf("ko = %d, Y[0][0] = %g\n", y.kx, Y[0]);

  /* The weights against MF16-A activations: the weight tensor is made once
     and reused by every call. */
  mf_acts_ref a = {malloc(T * mf_acts_code_stride(K, 16)),
                   malloc(T * mf_acts_scale_stride(K)), T, K, 16, MF_AUTO};
  check(mf_acts_from_values(X, MF_F32, &a, NULL));
  check(mf_tensor_linear(w, &a, &y, MF_AUTO, NULL));
  check(mf_acts_to_values(&y, MF_F32, Y, NULL));
  printf("ko = %d, Y[0][0] = %g\n", y.kx, Y[0]);

  free(y.codes);
  free(y.scales);
  free(a.codes);
  free(a.scales);
  mf_tensor_free(w);
  mf_tensor_free(x);
  return 0;
}
```

## Output formats and the rounding rules

Helpers that work on host memory and do not depend on a device.

```c
size_t mf_mf16a_ystride(size_t M);
size_t mf_mf16a_sstride(size_t M);
mf_status mf_decode_mf16(const uint16_t* codes, size_t M, size_t N,
                         int ko, float* out);
mf_status mf_decode_mf16a(const uint16_t* codes, const uint8_t* scales,
                          size_t M, size_t N, int ko, float* out);
uint16_t mf_round_mf16(int64_t hi, uint64_t lo, int E);
uint16_t mf_round_mf16_div(int64_t hi, uint64_t lo, int E, uint32_t mu);
uint32_t mf_mf16a_scale_byte(uint64_t hi, uint64_t lo, int e3);
mf_status mf_mf16a_encode(const int64_t* hi, const uint64_t* lo,
                          size_t M, size_t N, int E, uint16_t* codes,
                          uint8_t* scales);
void mf_output_scaling(float t, int kx, int ko, int64_t* mt, int* E);
mf_status mf_rel_table(int q, int32_t* table);
```

| Function | Meaning |
|---|---|
| `mf_mf16a_ystride(M)`, `mf_mf16a_sstride(M)` | codes (elements) and scale bytes of one row of an MF16-A output of `M` features |
| `mf_decode_mf16` | the values of MF16 codes (`M x N`, index `m * N + n`) as `N x M` floats under `ko` |
| `mf_decode_mf16a` | the values of MF16-A codes and scale bytes as `N x M` floats under `ko` |
| `mf_round_mf16(hi, lo, E)` | the MF16 code of `num * 2^E`, `num` the 128-bit integer with halves `hi` (signed) and `lo` |
| `mf_round_mf16_div(hi, lo, E, mu)` | the MF16 code of `num * 2^E / mu`, `mu` 8 to 15 |
| `mf_mf16a_scale_byte(hi, lo, e3)` | the MF16-A scale byte of a block whose largest magnitude is the unsigned 128-bit integer `P`, for `P * 2^e3` (127 when even the largest scale is too small, 0 for an all-zero block) |
| `mf_mf16a_encode(hi, lo, M, N, E, codes, scales)` | the MF16-A encoding of `M x N` exact values (index `m * N + n`) into the layout of `mf_output` |
| `mf_output_scaling(t, kx, ko, &mt, &E)` | the signed 24-bit significand `mt` and the exponent `E` of the output scaling of a product with weight scale `t`, activation exponent `kx` (for MF16-A activations `kx - 11`) and output exponent `ko`; either output pointer may be NULL |
| `mf_rel_table(q, table)` | the 16 entries of the table of the relative code for the range `q` (1 to 32; otherwise `MF_ERROR_ARGUMENT`) |

All of them round to the nearest node, ties toward the smaller magnitude,
saturating at the top node. `mf_round_mf16` and `mf_mf16a_encode` are the
rounding of a product written out; they take exact integers and are the
reference for checking a kernel against exact arithmetic.

## Calling sequence

1. Encode or load the weights once per layer: `mf_weights_encode_*` or
   `mf_weights_load`. Keep the object for the life of the layer.
2. Put the activations into an MF-A tensor: `mf_acts_from_values` into caller
   buffers, or `mf_acts_encode_*` into a library object.
3. Compute: `mf_linear` (tensors in caller memory) or `mf_gemm` (library
   tensors, any destination).
4. Read the result: `mf_acts_to_values`, or the `values`, `codes`, `scales` and
   `exact_*` destinations of `mf_gemm`.
5. Free the objects with `mf_weights_free` and `mf_acts_free`.

Host, MF16-A activations and output:

```c
#include <stdio.h>
#include <stdlib.h>
#include <mf/mf.h>

static void check(mf_status s) {
  if (s != MF_OK) {
    fprintf(stderr, "mf: %s\n", mf_last_error());
    exit(1);
  }
}

int main(void) {
  enum { M = 64, K = 128, N = 3 };  /* weight rows, row length, tokens */
  float W[M * K], X[N * K], Y[N * M];
  for (int i = 0; i < M * K; ++i) W[i] = (float)((i * 37) % 101 - 50) / 50.0f;
  for (int i = 0; i < N * K; ++i) X[i] = (float)((i * 11) % 67 - 33) / 33.0f;

  /* Weights: BSMF4, blocks of 16, the layout of the CPU kernels. */
  mf_weights* w = NULL;
  check(mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD, MF_PROFILE_U,
                              NULL, &w));

  /* Activations: MF16-A in memory of the caller; the exponent is chosen. */
  void* xc = malloc(N * mf_acts_code_stride(K, 16));
  uint8_t* xs = malloc(N * mf_acts_scale_stride(K));
  mf_acts_ref x = {xc, xs, N, K, 16, MF_AUTO};
  check(mf_acts_from_values(X, MF_F32, &x, NULL));

  /* Y = X W^T as MF16-A; the output scale is chosen as well. */
  void* yc = malloc(N * mf_acts_code_stride(M, 16));
  uint8_t* ys = malloc(N * mf_acts_scale_stride(M));
  mf_acts_ref y = {yc, ys, N, M, 16, 0};
  check(mf_linear(w, &x, &y, MF_AUTO, NULL));
  check(mf_acts_to_values(&y, MF_F32, Y, NULL));

  printf("kx = %d, ko = %d, Y[0][0] = %g\n", x.kx, y.kx, Y[0]);
  free(xc); free(xs); free(yc); free(ys);
  mf_weights_free(w);
  return 0;
}
```

Library tensors, every destination of `mf_gemm`:

```c
#include <stdio.h>
#include <stdlib.h>
#include <mf/mf.h>

int main(void) {
  enum { M = 64, K = 128, N = 3 };
  float W[M * K], X[N * K];
  for (int i = 0; i < M * K; ++i) W[i] = (float)((i * 37) % 101 - 50) / 50.0f;
  for (int i = 0; i < N * K; ++i) X[i] = (float)((i * 11) % 67 - 33) / 33.0f;
  mf_weights* w = NULL;
  mf_acts* x = NULL;
  if (mf_weights_encode_f32(W, M, K, 8, 32, MF_LAYOUT_DWORD, MF_PROFILE_Q,
                            NULL, &w) != MF_OK ||
      mf_acts_encode_f32(X, N, K, MF_ACTS_MF8A, &x) != MF_OK)
    return 1;

  float values[N * M];                  /* token-major: values[n * M + m] */
  int64_t hi[M * N];                    /* exact acc*Q, index m * N + n */
  uint64_t lo[M * N];
  mf_output y = {MF_OUT_MF16A, mf_suggest_ko(w, x, MF_OUT_MF16A),
                 NULL, NULL, values, hi, lo};
  mf_status s = mf_gemm(w, x, &y, NULL);  /* NULL: CPU kernels */
  if (s != MF_OK) {
    fprintf(stderr, "status %d: %s\n", (int)s, mf_last_error());
    return 1;
  }
  printf("ko = %d, Y[0][0] = %g\n", y.ko, values[0]);
  mf_weights_free(w);
  mf_acts_free(x);
  return 0;
}
```

## Devices and streams

`mf_options.device = MF_DEVICE_CUDA` runs the call on the device
`cuda_device`. The library makes that device current for the duration of the call
and restores the caller's current device afterwards, so a framework that keeps
its own current device is not disturbed.

For the calls on tensors in the caller's memory, every pointer (values, codes,
scale bytes, outputs) is a device pointer of the selected device, and the work is
enqueued on `options->stream`. These calls return before the work has finished,
except as noted: `mf_acts_find_exponent`, and the calls with `MF_AUTO` exponents,
read a result back and wait for the stream. After any other call, synchronize the
stream (or enqueue the consumer on the same stream) before reading the output on
the host or freeing a buffer.

`mf_gemm`, `mf_weights_encode_*` and the `mf_tensor_*` calls other than
`mf_tensor_linear` and `mf_tensor_gemm_acts` do not take device pointers:
`mf_gemm` copies its activations to the device itself and returns when the
result is on the host, and the quantizers and the conversions of `mf_tensor_*`
work on host memory on the CPU. `mf_tensor_linear` and `mf_tensor_gemm_acts`
take device pointers for `x` and `y` (the tensors `w`, `a` and `b` stay in the
library and are copied to the device once).

```c
/* The device calls of one layer, all buffers in device memory. */
mf_options opt = {MF_DEVICE_CUDA, MF_KERNEL_AUTO, 0 /* device */, NULL};
mf_acts_ref x = {d_xc, d_xs, N, K, 8, MF_AUTO};   /* MF8-A */
mf_acts_ref y = {d_yc, d_ys, N, M, 16, 0};        /* MF16-A */
check(mf_acts_from_values(d_x, MF_F32, &x, &opt));
check(mf_linear(w, &x, &y, MF_AUTO, &opt));
check(mf_acts_to_values(&y, MF_F32, d_y, &opt));
```

The device copy of the weights is made on the first call that needs it and is
kept in the object, one per device for each kernel representation it uses.
Wait for every stream using an `mf_weights` or `mf_tensor` object before
calling `mf_weights_free` or `mf_tensor_free`. Keeping the object and any
caller-owned buffers alive until stream completion is required even after an
asynchronous API call has returned. First-use uploads and workspace growth
can also synchronize.

### Releasing CUDA workspaces

```c
mf_status mf_cuda_trim_cache(int cuda_device);
```

The library caches scratch storage by device and CUDA stream ID. This includes
activation planes for `mf_linear` and `mf_tensor_linear`, reduction scratch
for the layer functions, and exact sums for `mf_tensor_gemm_acts`. A stream
can retain its peak allocation after all tensors are released or after the
stream itself is destroyed. Call `mf_cuda_trim_cache` after retiring a group
of streams or after a large batch when the scratch memory is no longer useful.
If the device has cached scratch, the call waits for outstanding work there
before releasing it. It restores the caller's device and keeps device copies
owned by live weights and tensors. It also releases core GEMM scratch for
that device on the calling host thread. Other host threads release their core
scratch at thread exit or when they call the trim themselves. Subsequent
calls create scratch on demand.
Use it outside CUDA graph capture and before resetting the device. Calls
that use a stream workspace reject graph capture with `MF_ERROR_CUDA`, so
a graph cannot retain a pointer that a later trim would free. The trim entry
returns `MF_ERROR_NOT_BUILT` in a CPU-only build.

## Threads

- `mf_last_error` is per thread.
- Calls that take `const mf_weights*`, `const mf_acts*` or `const mf_tensor*`
  may run concurrently from several threads on the same objects. The device
  copies are created under a lock and the bound used by `MF_AUTO` is computed
  once. See [Devices and streams](#devices-and-streams) for object lifetime
  after an asynchronous call returns.
- Output buffers belong to one call at a time; the library does not protect two
  calls that write the same buffer.
- The device calls on one `(device, stream)` pair share a workspace of the
  library that is locked while a call enqueues its kernels, so concurrent
  callers on the same stream are serialised in order; callers on different
  streams run concurrently.
- Core GEMM scratch for `mf_tensor_gemm` and `mf_tensor_gemm_acts` is cached per
  host thread, device and stream ID. One host thread may alternate
  `options.cuda_device` between GPUs; each call restores the previous device.
  Caller-owned output buffers and streams must belong to the selected device.
- The CPU kernels use OpenMP; a call from several threads follows the nesting
  rules of the OpenMP runtime.
