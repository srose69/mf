# CUDA

The CUDA path computes `Y = X W^T` for BSMF weights, or MF weights without
blocks, and MF8-A or MF16-A activations on the GPU with `dp4a` integer dot
products, and operates on MF-A tensors that already live in device memory. The result is bit-identical to the
CPU kernels ([cpp.md](cpp.md)): every sum is an exact integer and every output
is rounded once, so the device, the kernel family, the tile and the stream do not
change a bit. The C interface reaches the same code with `MF_DEVICE_CUDA`
([c-api.md](c-api.md)); the formats are in [formats.md](formats.md); building
with CUDA is in [build.md](build.md).

## Requirements

| Item | Requirement |
|---|---|
| Library | built with CUDA: `MF_BUILT_CUDA` is 1 in `mf/build_config.hpp`, `mf_has_cuda()` is 1 |
| Device | compute capability 6.1 or newer (the `dp4a` instruction); a device below it makes the constructors throw |
| Machine code | sm_61 and the PTX of compute_61 by default (`CMAKE_CUDA_ARCHITECTURES`), so newer devices run through the PTX of the driver |
| Compiler | nvcc builds the library; a program that uses the classes below needs only a host C++ compiler, the CUDA runtime headers and `mf::mf` or `mf::shared` |
| Weights | `cols % 32 == 0`, fewer than 2^31 - 32 rows, any block size and profile |
| Activations | `cols % 32 == 0`, at least one row |

A CMake project links `mf::mf`; the target brings the include path of the CUDA
toolkit and the runtime, and the project needs no `CUDA` language of its own.

## Headers

| Header | Content |
|---|---|
| `mf/cuda/tensors.hpp` | `DeviceWeights`, `DeviceMfw`, `DeviceActs`, `DeviceResult`, `Options`, the downloads |
| `mf/cuda.hpp` | `mf::cuda::Gemm`, the product (BSMF and MFW weights) |
| `mf/cuda/core.hpp` | `DeviceCoreTensor`, `GemmCore`, `GemmCoreMf16a`: the product of two tensors of the core library, as a host tensor or as MF16-A in device buffers |
| `mf/cuda/codec.hpp` | tensors of the caller in device memory (`ActRef`), the casts, `Linear`, `Add`, `Multiply`, the functions of a layer |

All are in namespace `mf::cuda`. The classes and functions are exported from
libmf (static or shared) and can be called from ordinary C++ files.

## Example

```cpp
#include <cstdio>
#include <vector>

#include "mf/cuda.hpp"
#include "mf/encode.hpp"

int main() {
  constexpr size_t M = 200, K = 256, N = 37;
  std::vector<float> W(M * K), X(N * K);
  for (size_t i = 0; i < W.size(); ++i) W[i] = float((i * 37) % 101) / 50 - 1;
  for (size_t i = 0; i < X.size(); ++i) X[i] = float((i * 11) % 67) / 33 - 1;
  std::vector<uint8_t> wb = mf::EncodeBsmf(W.data(), M, K, 6, 32, {});
  std::vector<uint8_t> xb = mf::EncodeMf8a(X.data(), N, K);
  mf::BsmfView w = mf::ParseBsmf(wb.data(), wb.size());
  mf::ActView x = mf::ParseAct(xb.data(), xb.size());
  const int ko = mf::SuggestKo(w, x, mf::Output::kMf16a);

  try {
    mf::cuda::DeviceWeights dw(w);   // uploads the weights, once
    mf::cuda::DeviceActs dx(x);      // uploads the activations
    mf::cuda::DeviceResult dy(dw, dx, mf::Output::kMf16a);
    mf::cuda::Gemm(dw, dx, ko, dy);  // asynchronous on the default stream
    mf::Mf16aResult gpu = mf::cuda::DownloadMf16a(dy);  // synchronizes

    mf::Mf16aResult cpu = mf::GemmMf16a(w, x, ko);
    std::printf("identical to the CPU: %s\n",
                gpu.codes == cpu.codes && gpu.scales == cpu.scales ? "yes"
                                                                    : "no");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
```

## Tensors in device memory

All three classes are move-only. Constructing one allocates on the **current
device** at that moment.

### `DeviceWeights(const BsmfView&)`

Uploads the weights: row codes, relative codes and elements in groups of 32 rows
(the last group is padded with zero rows), the table of the relative code, the
row-scale lattice and, for profile Q, the lattice. A tensor in layout `kDword` is
permuted to `kLane` on the host before the upload. The constructor returns when
the data is on the device. Accessors: `Width()`, `Block()`, `Rows()`, `Cols()`,
`Scale()` (the tensor scale `t`), `profile()`, and raw device pointers for code
that launches its own kernels. It is the expensive object: make it once per
tensor and device.

### `DeviceActs`

`DeviceActs(const ActView&)` uploads packed codes and scale bytes; the BSMF GEMM
tile reads the codes. The GEMV kernels and the MFW tile read int8 planes:
`Planes(stream)` makes them on the first call, keeps them, and waits for that
stream before publishing them under a mutex. `Planes()` uses the default
stream. `Gemm` calls `Planes(options.stream)` when its kernels need them, so
concurrent first calls on shared const activations cannot read unfinished
planes, including on `cudaStreamNonBlocking` streams. Prepare them before a
latency-sensitive GEMV or graph capture; a call that needs to make them during
capture throws `std::runtime_error` before allocating or launching work.
`HasPlanes()` checks for them under the same mutex without making them.
The planes contain `V = K mu` (`mu = 8 .. 15`): two radix-128 planes for MF8-A
and three for MF16-A, with the sign on every plane.
`Rows()`, `Cols()`, `Kx()`, `Width()`,
`Exponent()` (the exponent the output scaling takes: `kx`, or `kx - 11` for
MF16-A), `Planes()`, `Plane()`, `Scales()`, `ScaleStride()`.

`DeviceActs::Borrow(planes, scales, rows, cols, scale_stride, kx, width)` wraps
planes and scale bytes that are already in device memory (`planes`: `int8_t`
planes of `rows x cols`, the second at `planes + rows * cols`, and the third
at `planes + 2 * rows * cols` for MF16-A; `scales`: rows of
`scale_stride >= cols / 32` bytes). The object does not own them: the caller
keeps them alive for as long as the object is used. It throws
`std::invalid_argument` for `rows < 1`, `cols % 32 != 0`, a width other than 8
or 16, or a short `scale_stride`. Such an object serves the GEMV kernels and the
MFW tile only: a BSMF product that needs the GEMM tile (more tokens than the
GEMV kernels take) throws `std::invalid_argument`, as the tile reads packed
codes.

`DeviceActs::BorrowCodes(codes, scales, rows, cols, code_stride, scale_stride,
kx, width, planes = nullptr)` instead borrows packed MF-A codes and scale bytes
(the codes in rows of `code_stride >= cols * width / 8` bytes, which and whose
address are multiples of 16, as the codec makes them; otherwise it throws
`std::invalid_argument`). The GEMM tile reads them. With `planes` the GEMV
kernels read those for the few tokens they take; without, the tile takes every
token. The caller retains the buffers until the stream completes.

### `DeviceResult`

`DeviceResult(M, N, kind, exact = false)` or `DeviceResult(dw, dx, kind, exact)`
allocates the outputs of an `M x N` product: for `Output::kMf16` `M x N` codes
(index `m * N + n`); for `Output::kMf16a` `N` rows of `Ystride()` codes and `N`
rows of `Sstride()` scale bytes. With `exact` it also allocates the two halves of
the exact 128-bit results (`M x N` `int64` and `uint64`). `ko` is set by the
product that fills it.

`DeviceResult::Borrow(M, N, kind, codes, scales)` writes into device buffers of
the caller (no exact values; `scales` only for MF16-A); it throws
`std::invalid_argument` for `M < 1`, `N < 1` or a missing buffer.

Downloads copy to host structures and synchronize: `DownloadMf16a(y)` returns
`Mf16aResult`, `DownloadMf16(y)` returns `Mf16Result`, `DownloadExact(y)`
returns `std::vector<i128>` (`M x N`). The call that does not match the kind of
the result, or `DownloadExact` on a result made without `exact`, throws
`std::invalid_argument`. The downloads copy on the default stream: if the product
ran on a stream created with `cudaStreamNonBlocking`, synchronize that stream
first.

## The product

```cpp
void mf::cuda::Gemm(const DeviceWeights& w, const DeviceActs& x, int ko,
                    DeviceResult& y, const Options& options = {});
template <class W, class A> void mf::cuda::Gemm(...);   // one format pair
```

The first form chooses the kernel from the formats of `w` and `x`. The template
form (`W` such as `Bsmf4B16`, `A` as `Mf16a`) names the pair and compiles to that
kernel only, with a compile-time error for a format that is not in the build.
`ko` is the output exponent; use `mf::SuggestKo` for one under which nothing
saturates. The call enqueues the work on `options.stream` and returns; the result
is in `y`, with `y.ko` set.

Errors:

| Exception | Condition |
|---|---|
| `std::invalid_argument` | `w.Cols() != x.Cols()`; `y` is not `w.Rows() x x.Rows()`; a row of the weights, the activations or the outputs too long for the 32-bit indexes of the kernels |
| `mf::NotBuiltError` (an `std::invalid_argument`) | the BSMF pair is not in the build or is excluded by the consumer's `MF_WEIGHTS` / `MF_ACTS`; for MFW, only the activation choice applies |
| `std::runtime_error` | a CUDA error (the message starts with `CUDA:`) |

### `Options`

| Member | Default | Meaning |
|---|---|---|
| `rows_per_warp` | 0 | weight rows per warp in the GEMV kernels for the static MF16 output: 0 is the tuned value, 1, 2 or 4 are accepted (4 only takes effect for 4 tokens or fewer, otherwise it is 2). The MF16-A output ignores it |
| `tile_only` | false | run the GEMM tile for all activation rows, never the GEMV kernels |
| `ctas` | 0 | CTAs of the MF16-A GEMV kernel; 0 launches as many as the multiprocessors hold |
| `stream` | `nullptr` | the stream of the product; null is the default stream |
| `index_limit` | 0 | the size at which a product is cut into pieces (0: 2^32); lowered by the tests |

The options select kernels and never change a result.

## Kernels

For a product of `N` activation rows (tokens) the library has four kernels:

| Kernel | Used for |
|---|---|
| GEMV, `GemvWarps` | the static MF16 output: a warp computes `rows_per_warp` weight rows for 1 to 8 tokens, so a weight row is read once and reused for every token of the group |
| GEMV, `GemvCtaMf16a` | the MF16-A output: a persistent CTA kernel, `ctas` CTAs, that share the work in units of 32 weight rows (one scale block of the output) |
| BSMF GEMM tile | 64 weight rows x 32 tokens (32 rows with two weight planes); packed weights and activation codes, decoded once per K tile in shared memory; 128 threads, launch bounds for four CTAs/SM; the outputs are rounded in the CTA |
| MFW GEMM tile | MF weights: 64 weight rows x 64 tokens; 256 threads |

With `N <= 8` (or `N <= 16`, tuned per weight format and block) all tokens go to
the GEMV kernels in groups of 8; otherwise the BSMF tile takes the first tokens
in passes of 32 (the MFW tile in passes of 64) and the GEMV kernels take the
remainder if it is at most that many groups. Weights of profile Q always use the
tile, even at `N = 1`: only profile U has the specialised BSMF GEMV path. This
matters when choosing a profile for single-token decoding; measure both on the
target shapes and device. The kernels use integer `dp4a` products, and `dp2a`
for MF16-A: its lattice
integers go to int16 lanes (centered on 32767) with the signs as a second
`dp4a`. The BSMF tile decodes weights and activations once per K tile, when it
stages them in shared memory; the loop over the chunks does no decoding. The
GEMV kernels and the MFW tile read int8 planes of the activations.

The sums are exact integers, which is the reason for the bounds on the lattice
integers of the weights (127 for width 4, 1440 for widths 6 and 8): they keep the
partial sums inside 32 bits until they are widened. The planes of the
activations carry the multiplier of the scale byte; the packed codes of the tile
apply it to the completed lattice dot. The 32 outputs of a scale block of the
MF16-A result lie in the tile of one CTA, which rounds them from the exact sums
in its shared memory: the BSMF GEMM is one kernel, with no buffer of sums and no
scale atomics.

The kernels index a buffer with 32 bits. A product whose weights, activations or
outputs reach 2^32 bytes (elements) is cut into pieces of weight rows and
activation rows below that size, each piece a product of its own. Pieces are
multiples of 64 rows, so the blocks of 32 outputs stay whole. A single row that is
longer than the limit throws `std::invalid_argument`.

`helpers/cuda` reports registers, occupancy and memory traffic of these kernels;
see [testing.md](testing.md).

## MF weights without blocks

The weights of [MFW](formats.md#mf-weights-without-blocks-mfw) (MF4, MF6, MF8
or MF16, profile U or Q, no block scale) have their own class and kernels, in
`mf/cuda/tensors.hpp`, `mf/cuda.hpp` and `mf/cuda/codec.hpp`.

- **`DeviceMfw(const MfwView&)`** uploads the elements in groups of 32 rows
  (the last group padded with zero rows) and, for profile Q, the lattice: the
  lattice integer of every magnitude index for the widths 4, 6 and 8, the starts
  and the steps of the 32 ranges for MF16. A view in layout `kDword` is
  permuted to `kLane` before the upload. The constructor throws
  `std::invalid_argument` for `cols % 32 != 0` or 2^31 - 32 rows and more, and
  `std::runtime_error` below compute capability 6.1. Move-only. Accessors:
  `Width()`, `Rows()`, `Cols()`, `Exponent()` (the exponent `e` of the tensor,
  the value of a code is `K 2^e`), `profile()`.
- **`Gemm(const DeviceMfw&, const DeviceActs&, ko, DeviceResult&, options)`** is
  the product, with the same arguments and errors as for BSMF weights. It runs
  the tile kernel of the width, the profile and the activation format at every
  number of activation rows; there are no GEMV kernels for these weights, so
  `Options::tile_only`, `rows_per_warp` and `ctas` change nothing. The output is
  MF16-A or MF16, and the exact values on request. `mf::SuggestKo(w, x, kind)`
  takes an `MfwView`.
- **`LinearMfw(w, x, y, ko, stream)`** is `Linear` for these weights: the
  activations and the output are `ActRef` tensors in device memory.
- The result is the same bits as the CPU kernel of
  [cpp.md](cpp.md#mf-weights-without-blocks) and the scalar reference.
- With CUDA enabled, every `MF_WEIGHTS` setting builds these kernels for all
  four widths and both profiles; `MF_WEIGHTS=none` removes BSMF kernels only.
  `MF_ACTS` still restricts the input activation kernels, and a missing or
  excluded activation format raises `NotBuiltError`. The consumer macro
  `MF_WEIGHTS` does not restrict MFW. See the
  [availability matrix](cpp.md#format-availability) and [build.md](build.md).

The C interface reaches these kernels through `mf_tensor_linear` with
`MF_DEVICE_CUDA` for a tensor without blocks ([c-api.md](c-api.md#mf-tensors)),
and runs the general product of two tensors (with or without blocks) on the
device with `mf_tensor_gemm` and `mf_tensor_gemm_acts`, over `mf::cuda::GemmCore`
and `GemmCoreMf16a` of `mf/cuda/core.hpp`: the tensors stay in the library, the
product copies the operands to the device once and keeps the copy. `GemmCore`
returns a tensor in host memory; `GemmCoreMf16a` writes MF16-A into device
buffers: the exact sums go to the library's stream workspace and a small kernel
rounds every block of 32 outputs with its
scale byte. The result is the same bits as the CPU with `alpha = 1` and no `C`;
the block size of a tensor with blocks is a multiple of 32. See
[Releasing CUDA workspaces](c-api.md#releasing-cuda-workspaces) for cache lifetime.

## MF-A tensors in device memory

`mf/cuda/codec.hpp` works on tensors that stay in buffers of the caller, so the
output of a layer is the input of the next with no host round trip.

```cpp
struct ActRef { void* codes; uint8_t* scales; size_t rows, cols; int width; int kx; };
```

`codes` has `rows` rows of `ActCodeStride(cols, width)` bytes, `scales` has
`rows` rows of `ActScaleStride(cols)` bytes (both multiples of 16), `width` is 8
or 16 and `kx` is the exponent of the tensor. The operands of a product and the
tensors to encode need `cols % 32 == 0`; the output of a product may have any
number of columns.

| Function | Effect | Waits for the stream |
|---|---|---|
| `CastToActs(values, Dtype, y, stream)` | encode `rows x cols` finite values of `Dtype::kF32`, `kF16` or `kBf16` (device memory) into `y` with exponent `y.kx`; the bytes equal those of the host encoders | no |
| `FindExponent(values, Dtype, rows, cols, width, stream)` | the exponent the host encoders would choose; throws `std::invalid_argument` for a NaN or an infinity | yes |
| `CastActs(x, Dtype, out, stream)` | write the values of `x` as `Dtype` into `out` (`rows x cols`) | no |
| `CastWeights(dw, Dtype, out, stream)` | the same for `DeviceWeights` | no |
| `Linear(dw, x, y, ko, stream)` | `y = x W^T` exact, rounded once to MF16-A; `y` has `width` 16, `x.rows` rows and `dw.Rows()` columns; sets `y.kx = ko` | no |
| `Add(a, b, y, ko, stream)`, `Multiply(a, b, y, ko, stream)` | elementwise, exact, rounded once to MF16-A with scale 2^ko; the operands MF8-A or MF16-A in any pair, same shape as `y`; sets `y.kx = ko` | no |
| `ActivationL1(x, stream)` | the largest row sum of `abs(K) * mu * 2^e`, where `e` is the exponent in the block's scale byte, the activation factor of the output bound (`mf::ActivationL1` on the host) | yes |
| `PeakExponent(x, stream)` | `e` such that every value of `x` is below 2^e (`INT32_MIN` for zeros) | yes |

`Add` needs the exponents `kx - h` of its operands (`h` 5 for MF8-A, 16 for
MF16-A) to differ by at most `kMaxAddExponentGap` (64). The casts to `kF32` are
exact; those to `kF16` and `kBf16` round to nearest, ties to even.

`CastWeights` decodes BSMF weights into an ordinary floating-point buffer and
uses double intermediates as the CPU decoder does (see
[Conversion to float](formats.md#conversion-to-float)). It is not part of
`Gemm` or `Linear`: their kernels read packed MF weights and compute integer
products, without this float/double conversion.

All of them throw `std::invalid_argument` for a null pointer, zero rows or
columns, `cols % 32 != 0` where required, a width other than 8 or 16, an exponent
outside the 16-bit range, operands of different shapes or an output of the wrong
width, and `std::runtime_error` for a CUDA error. They do not check that a pointer
is in device memory.

BSMF `Linear` passes the packed MF-A codes to the GEMM tile as they are, and
makes int8 planes in the workspace only when the GEMV kernels may run (at most
16 tokens, or a remainder of at most 16 after full passes of 32). `LinearMfw`
makes int8 planes for the MFW kernels. The workspace grows on demand for each
device and stream ID. Calls using the same workspace enqueue serially on the
host and run in stream order on the device. Call `mf::cuda::TrimWorkspace()`
to release cached scratch on the current device. It waits for outstanding
work that may use the workspace.

For graph capture use the overloads
`Linear(w, x, y, ko, LinearWorkspace{data, bytes}, stream)` and
`LinearMfw(w, x, y, ko, LinearWorkspace{data, bytes}, stream)` with caller-owned
device memory. `LinearWorkspaceBytes(w, x)` returns the required size (zero
when BSMF uses only the packed-code tile). Allocate it before capture, aligned
to 16 bytes, and keep it until every graph replay using it has completed and
the graph will no longer be launched. Do not share it between concurrent
streams or graph replays without ordering their use. These overloads allocate
no workspace and are unaffected by `TrimWorkspace()`.

```cpp
#include <cstdio>
#include <vector>

#include "mf/cuda.hpp"
#include "mf/cuda/codec.hpp"
#include "mf/encode.hpp"

using namespace mf::cuda;

int main() {
  constexpr size_t M = 64, K = 128, N = 4;
  std::vector<float> W(M * K), X(N * K);
  for (size_t i = 0; i < W.size(); ++i) W[i] = float((i * 37) % 101) / 50 - 1;
  for (size_t i = 0; i < X.size(); ++i) X[i] = float((i * 11) % 67) / 33 - 1;
  std::vector<uint8_t> wb = mf::EncodeBsmf(W.data(), M, K, 4, 16, {});
  mf::BsmfView w = mf::ParseBsmf(wb.data(), wb.size());
  DeviceWeights dw(w);

  cudaStream_t stream = nullptr;  // the default stream
  float *d_x, *d_y;
  void *d_xc, *d_yc;
  uint8_t *d_xs, *d_ys;
  cudaMalloc(reinterpret_cast<void**>(&d_x), N * K * sizeof(float));
  cudaMalloc(reinterpret_cast<void**>(&d_y), N * M * sizeof(float));
  cudaMemcpy(d_x, X.data(), N * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMalloc(&d_xc, N * ActCodeStride(K, 16));
  cudaMalloc(reinterpret_cast<void**>(&d_xs), N * ActScaleStride(K));
  cudaMalloc(&d_yc, N * ActCodeStride(M, 16));
  cudaMalloc(reinterpret_cast<void**>(&d_ys), N * ActScaleStride(M));

  ActRef x{d_xc, d_xs, N, K, 16, 0};
  x.kx = FindExponent(d_x, Dtype::kF32, N, K, 16, stream);  // waits
  CastToActs(d_x, Dtype::kF32, x, stream);

  ActRef y{d_yc, d_ys, N, M, 16, 0};
  const int ko = -10;
  Linear(dw, x, y, ko, stream);  // y.kx == ko
  CastActs(y, Dtype::kF32, d_y, stream);

  std::vector<float> out(N * M);
  cudaMemcpy(out.data(), d_y, out.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  std::printf("x.kx = %d, y.kx = %d, Y[0][0] = %g\n", x.kx, y.kx, out[0]);
}
```

(The example frees nothing and checks no `cudaMalloc`; production code does both.)

The functions of a layer work on the same tensors:

```cpp
mf::cuda::SwiGlu(gate, up, y, ko, stream);          // silu(gate) up
mf::cuda::Apply(mf::Function::kSoftmax, x, y, ko, nullptr, stream);
mf::cuda::Apply(mf::Function::kDivide, x, x2, y, ko, &flags, stream);
mf::cuda::RmsNorm(x, gain, eps_mantissa, eps_exponent, y, ko, stream);
```

`mf::Function` (`mf/ops.hpp`) lists them: sigmoid, tanh, GELU (tanh form),
exp2, exp, log2, sqrt, rsqrt, SiLU, softmax along the rows, pow, divide and
SwiGLU. The result is the bits of the host. A given `ko` keeps the call
asynchronous; `mf::kAutoOutputScale` runs the function twice and waits for the
stream, and so does a non-null `flags`.

## Streams and synchronization

- `Gemm`, `Linear`, the casts, `Add` and `Multiply` are asynchronous on their
  stream. `FindExponent`, `ActivationL1` and `PeakExponent` read a result back and
  wait for the stream. The first `Gemm` that needs owned activation planes also
  waits for its stream while preparing them; subsequent calls do not.
- The constructors of `DeviceWeights` and `DeviceActs` upload on the default
  stream and return when the data is on the device. The downloads synchronize as
  described above.
- A buffer, a `DeviceActs` or a `DeviceResult` must stay alive until the stream
  has finished with it.
- Prepare owned activation planes and allocate caller-owned `LinearWorkspace`
  before graph capture. Cached-workspace paths reject capture even after
  warmup: the cache can grow or be trimmed, so a graph must not retain its
  pointers. BSMF `Linear` needs no workspace for profile Q or a tile-only token
  count and can be captured as it is. Outside capture, warm up cached `Linear`
  and `LinearMfw` on the same stream at the largest required plane size to avoid
  allocation in a latency-sensitive call; a BSMF warmup must exercise GEMV.
- The C interface adds `mf_options.stream` for the calls on tensors of the
  caller; `mf_gemm` takes no stream and waits for the device.

## Several devices

Every object belongs to the device that was current when it was made. Make one
`DeviceWeights` per device, call `cudaSetDevice` before constructing it and before
every call that uses it, and create streams on the same device. The library does
not check that the current device matches the object. The workspaces of `Linear`
and the codec are per device and stream. The C interface does this for you: it
keeps one device copy of the weights per `cuda_device`, sets that device for the
call and restores the previous one.

The destructors of `DeviceWeights`, `DeviceMfw`, `DeviceActs` and `DeviceResult`
may run with any current device: they release their buffers with `cudaFree`.
Wait for all streams using an object before destroying it; do not reset its
device while the object is alive.

```cpp
for (int d = 0; d < devices; ++d) {
  cudaSetDevice(d);  // the objects below belong to device d
  mf::cuda::DeviceWeights dw(w);
  mf::cuda::DeviceActs dx(x);
  mf::cuda::DeviceResult dy(dw, dx, mf::Output::kMf16a);
  mf::cuda::Gemm(dw, dx, ko, dy);
  results.push_back(mf::cuda::DownloadMf16a(dy));
}
```

Every device returns the same bits, whatever its generation.

## Threads

Const calls on shared `DeviceWeights` and `DeviceActs` from several threads are
safe. A `DeviceResult` is written by the product: one thread at a time. The
workspace of the codec functions is locked per (device, stream ID), with separate
entries for each host thread's per-thread default stream. The scratch buffers
of the `core` CUDA library (`mf/core/*.cuh`) are cached per host thread, device
and stream ID. One host thread may switch devices between calls to
`mf_tensor_gemm` or `mf_tensor_gemm_acts`; their C API options select the device
and restore the caller's previous one. Different streams have different scratch
buffers. The caller must keep buffers alive and order their producers and
consumers across streams.

## Without CUDA

When the library is built without CUDA (`MF_CUDA=OFF`, or no working CUDA
compiler found) the classes above are not in libmf: a program that uses them does
not link. The C interface reports it at run time: `mf_has_cuda()` is 0 and every
call with `MF_DEVICE_CUDA` returns `MF_ERROR_NOT_BUILT`. Test `MF_BUILT_CUDA` (from
`mf/config.hpp`) to guard code that uses the CUDA headers.
