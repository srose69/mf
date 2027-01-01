# C++ interface

The C++ interface is a set of headers in namespace `mf`. The formats, the views
over tensor bytes, the result types and the rounding rules are header-only. The
encoders and the CPU kernels are compiled into libmf, so a program that encodes
tensors or computes a product links `mf::mf` or `mf::shared`.

Related pages: [formats.md](formats.md) for the formats, [c-api.md](c-api.md)
for the C interface over the same code, [cuda.md](cuda.md) for the device
classes, [build.md](build.md) for the build and `find_package(mf)`,
[python.md](python.md) and [torch.md](torch.md) for the Python package.

## Headers

| Header | Content | Needs libmf |
|---|---|---|
| `mf/base.hpp` | `i128`, `u128`, `Align16`, `Join128`, `MF_VERSION_*` macros | no |
| `mf/config.hpp` | the formats of the build, `NotBuiltError`, the compile-time format choice | no |
| `mf/formats/*.hpp` | the formats: `Bsmf4B8` ... `Bsmf8B32`, `Mf8a`, `Mf16a`, `BsmfView`, `ActView`, the parsers, `Relayout`, `DecodeBsmf`, the MF16 and MF16-A rounding and value functions; `MfwView`, `ParseMfw` and the rest of `mfw.hpp` ([MF weights without blocks](#mf-weights-without-blocks)) | no |
| `mf/out.hpp` | `Output`, `Out`, `Mf16Scales`, `MfwScales`, `Mf16aEncode` | no |
| `mf/encode.hpp` | `EncodeBsmf`, `EncodeMf8a`, `EncodeMf16a`, `DecodeActs`, `AutoKx` | yes (`AutoKx` no) |
| `mf/gemm.hpp` | the products (`GemmMf16a`, ..., `GemmMfw`), results, `Weights<W>`, `Acts<A>`, `SuggestKo` | yes for the products |
| `mf/ops.hpp` | `Add`, `Mul`, `Apply`, `RmsNorm`, `Function` and status flags for MF-A operations on the host | yes |
| `mf/cuda.hpp`, `mf/cuda/*.hpp` | the CUDA path ([cuda.md](cuda.md)) | yes |
| `mf/cuda/core.hpp` | `DeviceCoreTensor`, `GemmCore`, `GemmCoreMf16a` for C++ callers of the CUDA core | yes |
| `mf/mf.h` | the C interface ([c-api.md](c-api.md)) | yes |
| `mf/core/*.hpp`, `mf/core/*.cuh` | the core MF library, namespace `mf::core` (see below) | no |

`mf/encode.hpp` does not include `mf/config.hpp`; include `mf/gemm.hpp` (which
does) to get the format tags `Bsmf4B16` and so on.

## Requirements

- C++17 for every public header. The compiler must provide 128-bit integers
  (GCC, Clang, Intel icpx); the headers fail with an `#error` otherwise.
  MSVC `cl.exe` lacks `__int128`. On Windows, use a GCC or Clang toolchain
  whose target defines `__SIZEOF_INT128__`, for example GCC under WSL.
- libmf itself is built with C++23 by default (`MF_CXX_STANDARD`); the headers
  need no more than C++17. The tests and benchmarks use C++23.
- The include path needs `include/` of the source tree or of the install, and
  the directory that holds the generated `mf/build_config.hpp` (the build tree's
  `include/`, or the install). The CMake targets set both. Without
  `build_config.hpp` the headers assume that every format is built, which a
  linked program then finds out as an undefined symbol; use the targets.
- No alignment of the byte buffers is required.

## CMake

```cmake
cmake_minimum_required(VERSION 3.24)
project(app LANGUAGES CXX)
find_package(mf 3.0 REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE mf::mf)        # static libmf.a
```

| Target | Content |
|---|---|
| `mf::mf` | static library `libmf.a`: BSMF and MFW weights, MF8-A and MF16-A, the encoders, the CPU kernels, the C interface, and the CUDA path when built |
| `mf::shared` | the same as the shared library `libmf.so` |
| `mf::core` | the header-only core library `mf/core` (an interface target, no library) |

The C++ headers require C++17; the targets add the include directories.
`mf::mf` propagates OpenMP and the CUDA runtime when built with them, and
requires `CXX` in the consuming project. `find_package(mf)` loads the static
target by default in a C++ project and finds those dependencies again.
With `find_package(mf REQUIRED COMPONENTS shared)`, `mf::shared` needs neither
dependency discovery nor `CXX` for a C API caller; its runtime dependencies
still need to be installed. C++ CUDA callers also need the CUDA runtime headers.
Use `COMPONENTS core` for the header-only target without dependency discovery.
The package version check accepts the same major
version. With `add_subdirectory` or `FetchContent` the same three targets exist
and the tests, benchmarks and install rules are off.

When the library is built with exactly one BSMF weight format or one activation
format, the targets define `MF_WEIGHTS` or `MF_ACTS` for the consumer (see
[One format at compile time](#one-format-at-compile-time)).

### Format availability

| Interface | CMake `MF_WEIGHTS` | CMake `MF_ACTS` | Consumer macros |
|---|---|---|---|
| BSMF products (`BsmfView`, `DeviceWeights`) | selects width/block pairs; `none` removes all BSMF kernels | selects MF8-A / MF16-A input kernels | `MF_WEIGHTS` and `MF_ACTS` restrict untyped dispatch; explicitly typed products check that the pair was built |
| MFW products (`MfwView`, `DeviceMfw`) | no restriction: widths 4, 6, 8, 16 and both profiles are always built | selects MF8-A / MF16-A input kernels | `MF_ACTS` restricts dispatch; `MF_WEIGHTS` does not apply |
| Header-only `mf::core` | no restriction | no restriction | neither macro applies; `mf::core` propagates neither |

CUDA products additionally require `MF_CUDA` to have built the CUDA path.
The options select product kernels, not which tensor formats can be encoded
or parsed. A missing input kernel raises `NotBuiltError` in untyped C++ calls
and `MF_ERROR_NOT_BUILT` in the C interface; a typed BSMF product fails its
`static_assert` instead. Thus `MF_WEIGHTS=none` is an MFW-only product build,
not a build without weights, and an absent BSMF pair does not disable MFW of
the same width.

## Encoders

All encoders take row-major `float` or `double` values and return the bytes of
the tensor as `std::vector<uint8_t>`. The bytes are the serialised tensor: store
them, and parse them later with the functions in the next section. The values
must be finite and the shapes valid, otherwise `std::invalid_argument` is thrown.
Elements round to the nearest node, ties toward the smaller magnitude.

```cpp
std::vector<uint8_t> EncodeBsmf(const float* w, size_t rows, size_t cols,
                                int width, int block, const BsmfOptions& o);
std::vector<uint8_t> EncodeMf8a(const float* x, size_t rows, size_t cols);
std::vector<uint8_t> EncodeMf16a(const float* x, size_t rows, size_t cols);
```

`double` overloads exist for all of them, and `EncodeMf8a` and `EncodeMf16a`
have overloads with a trailing `int kx`.

| Function | Conditions (`std::invalid_argument` otherwise) |
|---|---|
| `EncodeBsmf` | `width` 4, 6 or 8; `block` 8, 16 or 32 and dividing `cols`; `rows` in 1 to 2^32 - 1; `cols` in 1 to 2^20; finite values; valid steps (no 0, lattice integer within 127 for width 4 and 1440 for widths 6 and 8) |
| `EncodeMf8a`, `EncodeMf16a` | `rows` and `cols` positive, `cols % 32 == 0`, `cols` at most 2^20, finite values, `kx` in the 16-bit range |

`BsmfOptions`:

| Member | Default | Meaning |
|---|---|---|
| `layout` | `Layout::kLane` | `kLane` is read by the CUDA kernels, `kDword` by the AVX2 CPU kernels |
| `profile` | `Profile::kU` | `kU`: the fixed lattice; `kQ` without `steps`: the encoder fits the steps to the weights |
| `steps` | `nullptr` | a table of steps for profile Q, one byte per range (4, 8 or 16 for width 4, 6, 8); a non-null table selects profile Q whatever `profile` says |

For CPU inference, set `options.layout = mf::Layout::kDword` when encoding
the weights. The default `kLane` uses the scalar reference path on the CPU,
including on CPUs with AVX2. Use `Relayout` once for existing `kLane` bytes.

Activations: without `kx` the exponent is the smallest that puts the smallest
nonzero block at scale byte 0 (`AutoKx` is that rule for a given smallest block
scale). With `kx` every block depends on its own values only.

`DecodeActs(const ActView&, float*)` writes the values of an activation tensor;
`DecodeBsmf(const BsmfView&, float*)` those of weights. Both are exact up to a
single rounding to float.

## Views

A view is a parsed header with pointers into the caller's bytes. **The bytes
must outlive the view.** Views are cheap to copy.

| Function | Result |
|---|---|
| `ParseBsmf(const uint8_t*, size_t)` | `BsmfView`: `w`, `b`, `q`, `rows`, `cols`, `t`, `profile`, `layout`, pointers to the row codes, relative codes and elements |
| `ParseAct(const uint8_t*, size_t)` | `ActView`: `w` (8 or 16), `kx`, `rows`, `cols`, `codes`, `stride`, `scale`, `sstride`; `Exponent()` |
| `Relayout(bytes, size, Layout)` | a copy of a BSMF tensor in the other layout |

Both parsers throw `std::invalid_argument` for anything that is not a tensor of
the format: wrong magic, nonzero reserved fields, an invalid shape, truncated
data, `q` outside 1 to 32, a non-finite scale `t`, an invalid step table; for
activations a width other than 8 or 16, a layout byte other than 1, `cols % 32 != 0`,
or more than 2^20 columns. The sizes of the regions are derived from the header
without wrap-around, so a forged header cannot make a view reach past the bytes.

`ActView::Exponent()` is the exponent that the output scaling takes: `kx` for
MF8-A and `kx - 11` for MF16-A.

## Products

Declared in `mf/gemm.hpp`. `Y = X W^T` for `M` weight rows and `N` activation
rows of equal `cols`; GEMV is the same call with one row. Accumulation is exact
in 128-bit integers and each output is rounded once. The result is the same bits
on every CPU, thread count and kernel and equals `GemmReference`.

| Function | Result |
|---|---|
| `GemmMf16a(w, x, ko)` | `Mf16aResult`: MF16-A codes and scale bytes |
| `GemmMf16a(w, x, ko, codes, scales, exact = nullptr)` | the same into caller buffers; `exact` receives `M x N` `i128` |
| `GemmMf16(w, x, ko)` | `Mf16Result`: MF16 codes with the static scale 2^ko |
| `GemmMf16(w, x, ko, codes)` | the same into `M x N` caller codes |
| `GemmExact(w, x, i128* out)` | the exact results `acc * Q`, `M x N`, index `m * N + n` |
| `Gemm(w, x, const Out&)` | any destination; `Out` is described below |
| `GemmReference(w, x, out)` | the scalar kernel, for any format and layout |
| `SuggestKo(w, x, Output)` | an exponent under which no output can saturate |

`w` is a `BsmfView` and `x` an `ActView`. `Output` is `Output::kMf16` or
`Output::kMf16a`.

Errors: `std::invalid_argument` if the operands differ in `cols`; `NotBuiltError`
(a subclass of `std::invalid_argument`) if the pair of formats is not in the
build or not allowed by the compile-time choice. A weight tensor with a block size
outside 8, 16, 32 cannot exist, so the scalar fallback never meets one.

On the CPU the kernel is chosen at run time: the AVX2 kernel for weights in
`Layout::kDword`, of profile U or Q, `cols % 32 == 0`, on a processor with AVX2
and FMA; the scalar reference otherwise (layout `kLane`, builds without AVX2).
The kernels use OpenMP; `OMP_NUM_THREADS` sets the thread count.

### Results

`Mf16aResult(M, N, ko)` takes **`M` features first, then `N` rows**.
For a shape expressed as `rows × cols`, use
`Mf16aResult::ForShape(rows, cols, ko)`. The result holds `codes`
(`N` rows of `Mf16aYstride(M)` `uint16_t`)
and `scales` (`N` rows of `Mf16aSstride(M)` bytes, one per block of 32
features). `Value(n, m)` is one output; `Decode()` returns all `N x M` outputs as
floats, token-major, exact. The padding of a row is zero. `MakeOut()` gives
the buffers and strides for elementwise operations and norms.

`Mf16Result(M, N, ko)` holds `M x N` `codes` (index `m * N + n`); `Value` and
`Decode()` likewise.

Free functions: `Mf16aValue(code, scale_byte, ko)`, `Mf16Value(code, ko)`,
`RoundMf16`, `RoundMf16Div`, `Mf16aNeed` (the scale byte of a block) and
`Mf16aEncode` (exact values to MF16-A) are the rounding rules, taking `i128`
or `u128` numerators.

### Output scale

`SuggestKo` evaluates the bound `max|w| * max_n sum_k |x_nk|` against the
largest value of the output format. It is a safe bound, so outputs are usually
well below it. `WeightBound(w)` and `ActivationL1(x)` are its two factors; the
first depends on the weights only, so a layer computes it once, and the overload
`SuggestKo(weight_bound, t, activation_l1, exponent, kind)` takes them.
The result is 0 when the bound is zero or not finite.

Use the same `Output` kind for the exponent and the product: the largest value
of MF16 and of MF16-A differ.

### `Out`, the low-level destination

`Out` collects the destinations of a kernel. `code` is the code array and `exact`
(optional) the `i128` array of exact results. A non-null `scale`, with `ystride`
and `sstride`, makes the codes MF16-A. `mt` and `E` are the output scaling of the product,
computed by `Mf16Scales(t, exponent, ko, mt, E)` with `t = w.t` and
`exponent = x.Exponent()`. The functions above fill `Out` for you; use it
directly for a destination they do not offer, for instance exact values together
with codes.

### Example

```cpp
#include <cstdio>
#include <vector>

#include "mf/encode.hpp"
#include "mf/gemm.hpp"

int main() {
  constexpr size_t M = 64, K = 128, N = 3;
  std::vector<float> W(M * K), X(N * K);
  for (size_t i = 0; i < W.size(); ++i) W[i] = float((i * 37) % 101) / 50 - 1;
  for (size_t i = 0; i < X.size(); ++i) X[i] = float((i * 11) % 67) / 33 - 1;

  // Weights: BSMF4, blocks of 16, the layout of the CPU kernels.
  mf::BsmfOptions options;
  options.layout = mf::Layout::kDword;
  std::vector<uint8_t> w_bytes = mf::EncodeBsmf(W.data(), M, K, 4, 16, options);
  std::vector<uint8_t> x_bytes = mf::EncodeMf16a(X.data(), N, K);

  // Views over the bytes; the vectors must outlive them.
  mf::BsmfView w = mf::ParseBsmf(w_bytes.data(), w_bytes.size());
  mf::ActView x = mf::ParseAct(x_bytes.data(), x_bytes.size());

  const int ko = mf::SuggestKo(w, x, mf::Output::kMf16a);
  mf::Mf16aResult y = mf::GemmMf16a(w, x, ko);
  std::vector<float> values = y.Decode();  // N x M, token-major
  std::printf("ko = %d, Y[0][0] = %g\n", ko, values[0]);
}
```

Build it against the installed package with the CMake lines above.

## MF weights without blocks

`mf/formats/mfw.hpp` holds the weights that carry no block scale: MF4, MF6, MF8
or MF16 in profile U or Q with one exponent per tensor
([formats.md](formats.md#mf-weights-without-blocks-mfw)). They are read like
BSMF weights: a view over bytes, a product with MF-A activations, the exact sum
rounded once into MF16-A or MF16.

| Function | Result |
|---|---|
| `MfwGeometry(w, rows, cols, profile, layout)` | the sizes and offsets of the regions of a tensor; `ReadCode` and `WriteCode(elements, row, col, code)` read and write one code in the layout of the tensor |
| `BlankMfw(geometry, exponent, steps)` | the bytes of a tensor of zero codes; `steps` is the step table of profile Q (`H` entries) and is ignored for profile U (null is accepted) |
| `ParseMfw(bytes, size)` | `MfwView`: `w`, `rows`, `cols`, `exponent`, `profile`, `layout`, `lattice`, the pointer to the elements; throws `std::invalid_argument` for anything that is not a valid tensor |
| `RelayoutMfw(bytes, size, Layout)` | a copy in the other layout |
| `DecodeMfw(view, float*)` | the `rows x cols` values `K 2^e`, row-major |
| `MfwLattice`, `MakeMfwLattice(w, steps)` | the lattice of a width and a step table: the lattice integer of every code, `Top()` |
| `MaxMfwElement(w)` | the largest lattice integer that the kernels take: 127, 1440, 1440, 131 071 for the widths 4, 6, 8, 16 |
| `GemmMfw(w, x, out)` | the product of the weights and an `ActView`; the AVX2 kernel for weights in `Layout::kDword`, `cols % 32 == 0`, the scalar `GemmMfwReference` otherwise |
| `GemmMf16a(w, x, ko)` | the product as an `Mf16aResult`, with `w` an `MfwView` and `x` an `ActView` |
| `SuggestKo(w, x, Output)` | an output exponent under which no output can saturate; the largest weight in the bound is the top node of the lattice |
| `MfwScales(exponent, act_exponent, ko)` | the exponent `E` of the exact sums of the product, `exponent + act_exponent + 8 - ko`; `Out::mt` is 1 |

`GemmMf16a` fills the output scaling for MFW weights and calls `GemmMfw`.
To provide your own buffers, pass an `Out` with `mt = 1` and
`E = MfwScales(...)` to `GemmMfw`. The sum is exact in 128-bit integers and
the result equals `GemmMfwReference` at any thread count. Errors:
`std::invalid_argument` if the operands
differ in `cols`; `NotBuiltError` if the build does not contain the activation
format. The CUDA product is `mf::cuda::Gemm(DeviceMfw, ...)`
([cuda.md](cuda.md)).

```cpp
#include <cstdio>
#include <vector>

#include "mf/encode.hpp"
#include "mf/gemm.hpp"

int main() {
  constexpr size_t M = 64, K = 128, N = 3;
  std::vector<float> X(N * K);
  for (size_t i = 0; i < X.size(); ++i) X[i] = float((i * 11) % 67) / 33 - 1;

  // Weights: MF8 of profile U, one exponent (the value of a code is K 2^-7),
  // in the layout of the CPU kernels. The codes are written one by one.
  const mf::MfwGeometry geometry(8, M, K, mf::Profile::kU, mf::Layout::kDword);
  std::vector<uint8_t> w_bytes = mf::BlankMfw(geometry, -7, nullptr);
  for (size_t r = 0; r < M; ++r) {
    for (size_t k = 0; k < K; ++k) {
      geometry.WriteCode(w_bytes.data() + geometry.elem_offset, r, k,
                         uint32_t((r * 5 + k * 3) % 256));
    }
  }
  std::vector<uint8_t> x_bytes = mf::EncodeMf16a(X.data(), N, K);

  // Views over the bytes; the vectors must outlive them.
  mf::MfwView w = mf::ParseMfw(w_bytes.data(), w_bytes.size());
  mf::ActView x = mf::ParseAct(x_bytes.data(), x_bytes.size());

  const int ko = mf::SuggestKo(w, x, mf::Output::kMf16a);
  mf::Mf16aResult y = mf::GemmMf16a(w, x, ko);
  std::vector<float> values = y.Decode();  // N x M, token-major
  std::printf("ko = %d, Y[0][0] = %g\n", ko, values[0]);
}
```

## Typed wrappers

`Weights<W>` and `Acts<A>` hold a parsed view whose format is checked when the
object is made; `W` is a tag such as `Bsmf4B16` and `A` is `Mf8a` or `Mf16a`.
The constructors take a pointer and size or a vector lvalue. They throw
`std::invalid_argument` for a format mismatch. Keep the storage and its
address valid for the lifetime of the wrapper. The vector overloads reject
rvalues, including a temporary returned by an encoder.

```cpp
mf::Weights<mf::Bsmf4B16> w(w_bytes);
mf::Acts<mf::Mf16a> x(x_bytes);
mf::Mf16aResult y = mf::GemmMf16a(w, x, ko);   // GemmMf16 likewise
mf::Gemm<mf::Bsmf4B16, mf::Mf16a>(w.view, x.view, out);
```

The typed products call the kernel of that one format pair directly. A format
that is not in the build is a compile-time error (`static_assert`) there. The
tag `Bsmf<W, B>` exists for every width and block; the aliases are `Bsmf4B8`,
`Bsmf4B16`, `Bsmf4B32`, `Bsmf6B8` ... `Bsmf8B32`.

### One format at compile time

A program that uses a single weight format and a single activation format can
name them: `-DMF_WEIGHTS=Bsmf4B16 -DMF_ACTS=Mf16a`. Then `mf::WeightsT` and
`mf::ActsT` are format tags that can be used as `Weights<WeightsT>` and
`Acts<ActsT>`. The untyped `Gemm(BsmfView, ActView, ...)` dispatches to the
selected pair for supported BSMF blocks. A tensor of another supported BSMF
format throws `NotBuiltError`. For a minimal static executable, build libmf
with the same format selection, or enable linker garbage collection (for
example, `-Wl,--gc-sections` on Linux) when linking a full archive and calling
only the specialized C++ path. The CMake targets define the format macros
when libmf was built with one format.

These `-D` values are compiler macros naming C++ types. The CMake cache options
of the same names take `bsmf4_b16` and `mf16a` instead (or lists, `all`, and
`none` for BSMF); they are not compiler flags. In a pip source build, use
`CMAKE_ARGS="-DMF_WEIGHTS=bsmf4_b16 -DMF_ACTS=mf16a"`. libmf and the Python
bindings dispatch over the built formats; the consumer macros are not injected
into the library. The BSMF choice has no effect on MFW or `mf::core`.

`mf::kBuiltWeights`, `mf::kBuiltMf8a`, `mf::kBuiltMf16a`, `mf::Built(w, b)` and
`mf::BuiltActs(width)` tell which formats a build has, and `MF_BUILT_INTEL` and
`MF_BUILT_CUDA` (0 or 1) whether the AVX2 and CUDA kernels are in it.

## Exceptions

| Type | When |
|---|---|
| `std::invalid_argument` | invalid shape, non-finite value, bytes that are not a tensor, operands that do not match |
| `mf::NotBuiltError` (derived from `std::invalid_argument`) | a format or device that the build does not contain |
| `std::bad_alloc` | host allocation failure |
| `std::runtime_error` | CUDA errors, in the device classes only |

No function returns an error code. A failing call leaves its output buffers in
an unspecified state.

## Threads

The host functions keep no mutable global state: inputs are read through const
pointers and only the outputs are written, so calls on separate outputs may run
at the same time. A view must not be used after its bytes are gone. The kernels
and the BSMF decoder use OpenMP internally.

## Functions of a layer

`mf/ops.hpp` provides these functions in namespace `mf`. They read MF8-A or
MF16-A `ActView`s on the host and write MF16-A to the caller's `Out` buffers.
SiLU and SwiGLU use the AVX2 kernel when available.

```cpp
unsigned Apply(Function f, const ActView& x, int ko,
               const Out& out, int* scale = nullptr);
unsigned Apply(Function f, const ActView& x, const ActView& x2, int ko,
               const Out& out, int* scale = nullptr);
unsigned RmsNorm(const ActView& x, const ActView& gain, uint32_t eps_mantissa,
                 int eps_exponent, int ko, const Out& out, int* scale = nullptr);
```

| `Function` values | Operands |
|---|---|
| `kSigmoid`, `kTanh`, `kGelu` (tanh form), `kExp2`, `kExp`, `kLog2`, `kSqrt`, `kRsqrt`, `kSilu`, `kSoftmax` (along each row) | `x` |
| `kPow`, `kDivide`, `kSwiGlu` | `x`, `x2`, with equal shapes. `kSwiGlu` computes `silu(x) * x2` |

`RmsNorm` takes a single row of gains with the same features as `x` and a
positive epsilon `eps_mantissa * 2^eps_exponent`. `ko` is the output exponent.
Use `mf::kAutoOutputScale` to choose it. A non-null `scale` receives the
exponent used, including when it is fixed. The return value is a bitmask of
`mf::kFlagInvalid` and `mf::kFlagOverflow` for `Apply`. `RmsNorm` returns zero.
For example, given an `ActView x`:

```cpp
auto y = mf::Mf16aResult::ForShape(x.rows, x.cols, 0);
unsigned flags = mf::Apply(mf::Function::kGelu, x, mf::kAutoOutputScale,
                           y.MakeOut(), &y.ko);
```

The corresponding CUDA functions are `mf::cuda::Apply`, `SwiGlu`, `Silu`
and `RmsNorm` ([cuda.md](cuda.md#mf-a-tensors-in-device-memory)).

## MF-A operations on the host

Include `mf/ops.hpp` and link libmf for `mf::Add` and `mf::Mul`. These are
the same exact scalar operations used by `mf_add` and `mf_mul` on the CPU
([c-api.md](c-api.md)).

```cpp
#include <cstdio>
#include <vector>

#include "mf/encode.hpp"
#include "mf/gemm.hpp"
#include "mf/ops.hpp"

int main() {
  constexpr size_t R = 2, C = 64;  // rows x cols, cols % 32 == 0
  std::vector<float> a(R * C), b(R * C);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = float(i % 13) - 6;
    b[i] = float(i % 7) / 4;
  }
  std::vector<uint8_t> ab = mf::EncodeMf16a(a.data(), R, C);
  std::vector<uint8_t> bb = mf::EncodeMf8a(b.data(), R, C);
  mf::ActView va = mf::ParseAct(ab.data(), ab.size());
  mf::ActView vb = mf::ParseAct(bb.data(), bb.size());

  const int ko = 0;
  auto sum = mf::Mf16aResult::ForShape(R, C, ko);
  mf::Add(va, vb, ko, sum.MakeOut());
  std::vector<float> s = sum.Decode();
  std::printf("%g + %g = %g\n", a[5], b[5], s[5]);
}
```

`Add(a, b, ko, out)` and `Mul(a, b, ko, out)` take two `ActView`s of the same
shape (MF8-A or MF16-A in any pair) and write MF16-A with the output scale
2^ko into `out`. Pass a fixed `ko` in −32768 through 32767.
They throw `std::invalid_argument` for operands of different
shapes and, for `Add`, when the exponents `kx - h` of the operands differ by
more than 64 (`h` is 5 for MF8-A and 16 for MF16-A). The sum and the product are
exact; the single rounding is the one of the MF16-A output of a product, so the
scale byte of each block of 32 is the smallest that clips nothing and every
element is rounded to the grid of the scale byte of its block. The result
equals the one the device functions in [cuda.md](cuda.md) produce.

## The core library

`mf/core` is a separate, header-only library in namespace `mf::core`: the formats
MF4, MF6, MF8 and MF16 in profiles Q and U as a general tensor type, with
quantizers, conversion between formats and floating-point types, and exact GEMV
and GEMM (`D = Q(alpha * A * B^T + beta * C)`) on the CPU (`mf/core/gemm.hpp`)
and on CUDA (`mf/core/gemm.cuh`). Include `mf/core/mf.hpp`, `quant.hpp`,
`gemv.hpp` and `gemm.hpp` and link `mf::core`; no libmf is needed. It uses
OpenMP and AVX2 when the compiler enables them. The core formats are independent
of BSMF and MF-A. Each host thread caches CUDA scratch by device and stream ID,
so it can submit work to several GPUs or streams. Upload each `DeviceTensor`
on the device where it will be used. A launch with operands from a different
device throws `std::invalid_argument` before enqueuing a kernel.

`mf::core::cuda::TrimScratch()` releases the calling thread's cached scratch
on the current device, including entries for destroyed streams. CUDA may wait
for pending work when releasing the buffers. Thread exit also releases that
thread's cache, preserving the current device. Keep input tensors and output
buffers alive until their stream finishes. Calls that acquire scratch reject
CUDA graph capture.

The library wraps the CUDA product for callers that do not compile CUDA
(`mf/cuda/core.hpp`, needs libmf): `mf::cuda::DeviceCoreTensor` copies a
`mf::core::Tensor` to the current device. `mf::cuda::GemmCore(a, b, out, scale,
stream)` returns the product `A B^T` as a tensor in host memory, the same bits
as the CPU with `alpha = 1` and no `C`; it waits for the stream.
`mf::cuda::GemmCoreMf16a(a, b, y, ko, stream)` writes the product as MF16-A into
the device buffers of an `ActRef` `y` and returns the output exponent (`ko`
empty: the smallest one under which no output saturates). On the CPU the exact
sums are `mf::core::GemmSums(A, B, sums)`, which returns the exponent of their
unit. The C interface (`mf_tensor_gemm` and `mf_tensor_gemm_acts` with
`MF_DEVICE_CUDA`) uses them.
