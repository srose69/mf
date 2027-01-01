# The Python package mf

The package `mf` encodes NumPy arrays (or PyTorch tensors, or lists) as BSMF weights and MF-A activations, runs the exact product on the CPU or on a CUDA device, and returns the result as codes, scale bytes and float32 values. It is a thin layer over `libmf`; every array is a host array and every call blocks until its result is in host memory. For PyTorch tensors that stay on the device, see [torch.md](torch.md).

Related pages: [formats.md](formats.md) (the formats, layouts and bytes), [torch.md](torch.md), [c-api.md](c-api.md), [cpp.md](cpp.md), [cuda.md](cuda.md), [build.md](build.md).

## Install

```
pip install multifloat             # the package mf with libmf inside
pip install "multifloat[torch]"    # with the PyTorch integration (torch >= 2.4)
```

The distribution is called `multifloat`; the module is `mf` (`import mf`). The package needs Python 3.9 or newer and NumPy 1.22 or newer. The published 3.1.0 wheel for Linux x86-64 (`manylinux_2_26` / `manylinux_2_28`, glibc 2.26 or newer) contains the CPU kernels (AVX2 and FMA, selected at run time) and the CUDA kernels for compute capability 6.1 and newer (the NVIDIA driver is needed, not the toolkit). No prebuilt wheels are provided for macOS or Windows. On other platforms pip needs a source build with a suitable C++23 compiler with 128-bit integers; Python alone is not enough. Source builds include the CUDA kernels when `nvcc` is found; `pip install .` in a checkout does the same. See [build.md](build.md) for the toolchain requirements and build options.

`libmf` is looked up in this order:

1. the path in the environment variable `MF_LIBRARY`;
2. the package directory (an installed wheel);
3. the newest `build/*/libmf.so` of the source tree.

If none is found, `import mf` raises `OSError`. A path in `MF_LIBRARY` that cannot be loaded also raises `OSError`.

## Contents of the package

| name | what it is |
|---|---|
| `mf.Weights` | BSMF weights; `Weights.encode`, `Weights.from_bytes` |
| `mf.Acts` | MF8-A or MF16-A activations; `Acts.encode`, `Acts.from_bytes` |
| `mf.Tensor` | a general MF tensor (MF4, MF6, MF8 or MF16, profile U or Q, with a tensor exponent and optionally multipliers of blocks); `Tensor.from_values`, `values`, `requantize` |
| `mf.gemm` | the product `Y = X W^T` |
| `mf.Result` | the result of `gemm` |
| `mf.suggest_ko` | an output scale under which no output saturates |
| `mf.has_cuda` | whether the library can use a CUDA device |
| `mf.MFError` | the exception of a failed call of the library |
| `mf.__version__` | the version string of the library, for example `3.1.0` |
| `mf.ops` | native arithmetic, activations and normalization on MF-A tensors |
| `mf.torch` | the optional PyTorch integration ([torch.md](torch.md)) |

## Quick start

```python
import numpy as np
import mf

rng = np.random.default_rng(0)
W = rng.standard_normal((64, 128)).astype(np.float32)   # 64 output features, K = 128
X = rng.standard_normal((5, 128)).astype(np.float32)    # 5 tokens

w = mf.Weights.encode(W, width=4, block=16)             # BSMF4, blocks of 16
x = mf.Acts.encode(X, width=16)                         # MF16-A
y = mf.gemm(w, x)                                       # MF16-A result, on the CPU
print(y.values.shape)                                   # (5, 64)
print(np.abs(y.values - X @ w.decode().T).max() < 1e-2)  # True: the product of the decoded values
```

`y.values` is the product of the encoded operands, not of `W` and `X`: the encodings round.

## Weights.encode

```
mf.Weights.encode(w, width=4, block=16, device="cpu", profile="u", steps=None)
```

| parameter | meaning |
|---|---|
| `w` | a 2-D array of finite values, `rows x cols` |
| `width` | element width: 4, 6 or 8 |
| `block` | block size: 8, 16 or 32; `cols` must be a multiple of it |
| `device` | `"cpu"` or `"cuda"`: the layout of the elements, `kDword` for the CPU kernels and `kLane` for the CUDA kernels ([formats.md](formats.md#layouts)). It is not a device index and not a placement: the encoder always runs on the host. A tensor of the other layout also runs, see below |
| `profile` | `"u"` (profile U) or `"q"` (profile Q: the encoder fits the lattice to the weights) |
| `steps` | the step table of profile Q, one byte per range: 4, 8 or 16 values for the widths 4, 6, 8. Only with `profile="q"`; another length raises `ValueError` |

The input:

- NumPy arrays of dtype float32 and float64 are used as they are (float64 is not rounded to float32). Other dtypes (float16, integers, booleans) are converted to float32, and lists go through `numpy.asarray`.
- A PyTorch tensor (any device) is detached, copied to the host and used if it is float32 or float64; other dtypes go through `.float()`.
- The array must have exactly 2 dimensions. A non-contiguous array is copied.
- `rows` is any number from 1; `cols` is at most `2^20`. NaN and infinity are rejected.
- A tensor scale outside the positive finite float32 range raises `MFError`
  (status 1); it is never silently rounded to zero.

Returns an `mf.Weights` object that owns a copy of the encoded bytes.

Properties of `mf.Weights`:

| property | type | meaning |
|---|---|---|
| `width`, `block` | int | the format |
| `rows`, `cols`, `shape` | int, int, tuple | the shape of `W` (`shape` is `(rows, cols)`) |
| `q` | int | the range of the relative code: `q / 4` octaves; the encoder chooses 3 to 16 |
| `scale` | float | the float32 tensor scale `t` |
| `layout` | int | 0 `kLane` (CUDA kernels), 1 `kDword` (CPU kernels); `mf.LAYOUT_LANE`, `mf.LAYOUT_DWORD` |
| `profile` | int | 0 profile U, 1 profile Q |
| `info` | ctypes structure | all of the above in one call (`width`, `block`, `q`, `rows`, `cols`, `scale`, `layout`, `profile`) |

Methods:

| method | result |
|---|---|
| `decode()` | the values as a `rows x cols` float32 array: the integer `K · T · Q` is exact, the scaling by `t / 256` rounds to float32 |
| `to_bytes()` | a `bytes` copy of the serialized tensor ([formats.md](formats.md#serialized-bytes)) |
| `Weights.from_bytes(data)` | the tensor of serialized bytes (any bytes-like object; the bytes are copied) |

`copy.copy`, `copy.deepcopy` and `pickle` work: they go through the bytes, and every copy owns its tensor.

```python
w2 = mf.Weights.from_bytes(w.to_bytes())
print(w2.to_bytes() == w.to_bytes(), w.shape, w.width, w.block, w.layout, w.profile)
# True (64, 128) 4 16 1 0
```

A tensor in the layout of the other device is valid: on a CUDA device it is permuted on upload (once per device), and on the CPU a `kLane` tensor runs on the scalar kernel instead of the AVX2 kernel. The results are the same bits.

### Profile Q

```python
wq = mf.Weights.encode(W, width=4, block=8, profile="q")                       # fitted table
wt = mf.Weights.encode(W, width=4, block=8, profile="q", steps=[1, 2, 3, 7])   # given table
print(wq.profile, wt.profile)
# 1 1
```

A table with a step of 0 or with a largest lattice integer above the limit (127 for width 4, 1440 for widths 6 and 8) raises `MFError`. See [formats.md](formats.md#profile-q).

## Acts.encode

```
mf.Acts.encode(x, width=8, kx=None)
```

| parameter | meaning |
|---|---|
| `x` | a 2-D array of finite values, `rows x cols`, `cols` a multiple of 32 (same input types as `Weights.encode`) |
| `width` | 8 (MF8-A) or 16 (MF16-A) |
| `kx` | the exponent of the tensor. `None`: the exponent that puts the smallest nonzero block at scale byte 0 (computed from the whole array). An integer: that exponent, and a row encodes to the same bytes in every batch; the input is first converted to float32 |

`kx` is a signed 16-bit integer; a value outside the range raises `ValueError`. The exponent that was chosen or given is the property `kx`. An all-zero array gets `kx = 0`.

Properties: `width` (8 or 16), `rows`, `cols`, `shape`, `kx`, `info` (a structure with `rows`, `cols`, `kx`, `width`). Methods: `decode()` (a `rows x cols` float32 array, exact), `to_bytes()`, `Acts.from_bytes(data)`, with the same copy and pickle behavior as `Weights`.

```python
x8 = mf.Acts.encode(X, width=8)
print(x8, x8.kx, x.kx)
x_fixed = mf.Acts.encode(X, width=16, kx=-4)
print(x_fixed.kx)
# mf.Acts(MF8-A, 5 x 128, kx = -4) -4 -1
# -4
```

How the scale bytes and `kx` define the values is in [formats.md](formats.md#mf-a-activations-and-outputs).

## Tensor

```
mf.Tensor.from_values(x, format="mf8u", scale=None, block=0)
```

The general MF tensor of the core library ([formats.md](formats.md#general-mf-tensors), [c-api.md](c-api.md#mf-tensors)): the elements of one of the formats `"mf4q"`, `"mf4u"`, `"mf6q"`, `"mf6u"`, `"mf8q"`, `"mf8u"`, `"mf16q"`, `"mf16u"`, one exponent for the tensor and, with `block` a multiple of 8, a multiplier of its own (an MF16-U code) for every block of a row.

| parameter | meaning |
|---|---|
| `x` | a 2-D array as for `Weights.encode`; float64 is rounded to float32 |
| `format` | the element format, as above |
| `scale` | the tensor exponent, -160 to 160. `None`: the smallest at which the largest value (with blocks, the largest block) does not saturate |
| `block` | 0: one exponent for the tensor; otherwise a multiple of 8 |

Values are rounded to the nearest node, ties toward the smaller magnitude; a NaN becomes the code 0 and an infinity saturates, and `flags` (1 invalid, 2 overflow, 4 inexact, 8 underflow, as a bit set) says so.

| attribute or method | meaning |
|---|---|
| `shape`, `format`, `scale`, `block`, `flags` | the header of the tensor |
| `values(dtype=numpy.float32)` | the values, rows x cols float32 or float16; each is computed exactly and rounded to nearest even |
| `requantize(format, scale)` | the tensor in another format and exponent, the exact values rounded once; the result has no blocks |

The tensor is in memory of the library, and the quantizers and conversions run on the CPU. Its product with MF-A activations is `torch.nn.functional.linear(acts, tensor)` of `mf.torch` ([torch.md](torch.md#mf-tensors-as-weights)): exact, rounded once to MF16-A, on the CPU or, for a tensor without blocks, on a CUDA device with the same bits; with blocks it runs on the CPU only. The tensor has no serialized bytes yet: it cannot be pickled or copied. MFW serialization and the product of two tensors are in C only.

## gemm

```
mf.gemm(w, x, output="mf16a", ko=None, device="cpu", exact=False, reference=False)
```

Computes `Y = X W^T` for `w` (`M x K`) and `x` (`N x K`). Each output is the exact sum of the products of the operand values, rounded once.

| parameter | meaning |
|---|---|
| `w`, `x` | an `mf.Weights` and an `mf.Acts` with the same `cols`. Every combination of weight format and activation width is accepted |
| `output` | `"mf16a"` (MF16-A: a scale byte per block of 32 outputs) or `"mf16"` (MF16: one static scale `2^ko`) |
| `ko` | the output scale `2^ko`. `None`: `suggest_ko(w, x, output)` |
| `device` | `"cpu"`, `"cuda"` (device 0) or `"cuda:<index>"` (the index in the CUDA runtime of the process, for example after `CUDA_VISIBLE_DEVICES`) |
| `exact` | also return the exact integer results |
| `reference` | run the scalar CPU kernel instead of the AVX2 kernel; with a CUDA device it raises `MFError` |

The results are the same bits for every `device`, every `reference` and every thread count ([formats.md](formats.md#determinism)).

On a CUDA device the weights are uploaded on the first call for that device and the copy stays with the `mf.Weights` object (it is freed with it); the activations are uploaded on every call. The call synchronizes the device and downloads the result. The current CUDA device of the process is restored when the call ends.

### Result

`gemm` returns an `mf.Result`:

| attribute | content |
|---|---|
| `output` | `"mf16a"` or `"mf16"` |
| `ko` | the output scale that was used |
| `values` | `N x M` float32, token-major (like `torch.nn.Linear`). Exact: every MF16 and MF16-A value is a float32 |
| `codes` | uint16. MF16-A: `N x ystride`, the codes of every token, where `ystride` is `M` rounded up to a multiple of 8 and the padding after `M` is zero. MF16: `M x N` |
| `scales` | MF16-A: `N x sstride` uint8, one scale byte per block of 32 outputs of a token (`sstride` is the number of blocks rounded up to a multiple of 16; the padding is zero). `None` for MF16 |
| `exact` | `None`, or with `exact=True` an `M x N` array of dtype `object` with the exact results `acc · Q` as Python integers |

An MF16-A result is itself the activation tensor of the next layer (`kx = ko`): re-encoding `values` with `Acts.encode(values, 16, kx=ko)` gives the same codes and scale bytes, if the number of outputs is a multiple of 32.

The exact integer is the dot product of the integer parts of the weight and activation values; the value of an output is `exact · t / 256 · 2^(kx - 5)` for MF8-A activations and `exact · t / 256 · 2^(kx - 16)` for MF16-A, with `t = w.scale` and `kx = x.kx`, up to the one final rounding:

```python
r = mf.gemm(w, x, exact=True)                                   # x is MF16-A
approx = r.exact.astype(np.float64) * w.scale / 256 * 2.0 ** (x.kx - 16)   # M x N
print(np.abs(approx.T - r.values).max() < 1e-2)
# True
```

### suggest_ko

```
mf.suggest_ko(w, x, output="mf16a")
```

Returns the smallest integer `ko` under which no output of `w x^T` can saturate, from the bound `max|w| · max_n Σ_k |x_nk|`. The bound is conservative: real outputs lie below it, and MF16-A keeps full precision over the range below the largest value of a block through its scale bytes. For an all-zero product the result is 0. `output` is `"mf16a"` or `"mf16"`; any other string raises `KeyError`. The result depends on the whole activation tensor, so it changes with the batch; give `ko` to `gemm` when a row must not depend on its batch.

```python
ko = mf.suggest_ko(w, x)
y2 = mf.gemm(w, x, ko=ko + 3)
print(y2.ko == ko + 3)
# True
```

### MF16 output

```python
y16 = mf.gemm(w, x, output="mf16")
print(y16.codes.shape, y16.scales, y16.values.shape)
# (64, 5) None (5, 64)
```

## Devices

```python
if mf.has_cuda():
    yc = mf.gemm(w, x, device="cuda")
    print(np.array_equal(yc.codes, y.codes) and np.array_equal(yc.values, y.values))
```

`mf.has_cuda()` returns `True` when the library was built with the CUDA kernels and the runtime sees a device of compute capability 6.1 or newer; otherwise `False`. It does not raise.

| situation | behavior |
|---|---|
| `device="cuda"` and a library built without CUDA | `MFError`, status 3 (not built) |
| `device="cuda"` and no visible device | `MFError`, status 4 (CUDA) with the message of the runtime |
| `device="cuda:<index>"` out of range | `MFError`, status 4 |
| a CPU without AVX2 (or without FMA) | the scalar kernel runs, with the same bits and at a lower speed; there is no error |
| a CPU kernel for a format that was left out of the build | `MFError`, status 3 |
| `reference=True` with a CUDA device | `MFError`, status 1 |

## mf.ops

`mf.ops` takes `mf.Acts` on the CPU or `mf.torch.Acts` on the tensor's device.
Each operation returns MF16-A as the same kind of tensor. `mf.Acts` works
without PyTorch. Operands of a call must use the same kind of tensor.

```python
import mf
import mf.ops

gate = mf.Acts.encode([[0.5] * 32], width=8)
up = mf.Acts.encode([[2.0] * 32], width=16)
y = mf.ops.swiglu(gate, up)
probabilities = mf.ops.softmax(y).decode()
```

The binary operations `add`, `mul`, `div`, `pow` and `swiglu` take two
tensors of the same shape. `rms_norm(x, gain, eps=1e-6)` takes one row of
gains for the columns of `x`. The unary operations are `sigmoid`, `tanh`,
`gelu`, `silu`, `exp`, `exp2`, `log2`, `sqrt`, `rsqrt` and row-wise `softmax`.
All take `ko=None` to choose the output exponent or an explicit `ko` to fix
it. See [the PyTorch integration](torch.md#operations-on-activations) for
the corresponding torch operations.

## Errors

Every failed call of the library raises `mf.MFError`, a subclass of `RuntimeError`. Its `status` attribute is the status code of the C interface and its message is the message of the library.

| status | name | when |
|---|---|---|
| 1 | argument | an invalid value: width not 4, 6 or 8; block not 8, 16 or 32 or not dividing `cols`; `cols` not a multiple of 32 for activations; 0 rows or 0 columns; `cols` above `2^20`; NaN or infinity in the input; an invalid step table; `kx` outside 16 bits; operands with different `cols` in `gemm`; `reference=True` on CUDA |
| 2 | format | `from_bytes` of bytes that are not a valid tensor: wrong magic, nonzero reserved bytes, invalid width, block, shape, `q` or scale, a truncated buffer |
| 3 | not built | a format or a device that the library does not contain |
| 4 | CUDA | an error of the CUDA runtime: no device, an invalid device index, an allocation or a kernel failure |
| 5 | memory | the library could not allocate host memory |
| 6 | internal | any other error |

The Python code raises `ValueError` before it calls the library for:

- integer arguments outside their representation: `width` and `block` are
  signed 32-bit integers, steps are bytes (0 to 255), `kx` and `ko` are signed
  16-bit integers. A non-integer argument, including a float, raises `TypeError`;
- an array that is not 2-D (`Weights.encode`, `Acts.encode`);
- `device` other than `"cpu"` or `"cuda"` in `Weights.encode`;
- `profile` other than `"u"` or `"q"`, or `steps` with profile `"u"`, or `steps` of a length other than 4, 8 or 16 for the width;
- `width` other than 8 or 16 in `Acts.encode`;
- `output` other than `"mf16a"` or `"mf16"` in `gemm`;
- `device` other than `"cpu"`, `"cuda"` or `"cuda:<index>"` in `gemm`.

An empty PyTorch or NumPy array with 0 rows raises `MFError` (status 1).

## Memory ownership and threads

- Every `mf.Weights` and `mf.Acts` owns its tensor, a copy of the bytes in memory of the library. The encoders do not keep a reference to the input array, `from_bytes` copies its argument, and `to_bytes` returns a `bytes` copy. The tensor is freed when the Python object is collected.
- The arrays of a `Result` are NumPy arrays that own their memory and do not refer to the library.
- A `Weights` object that ran on a CUDA device also owns the copy on that device. It is freed with the object.
- The calls release the GIL (they go through `ctypes`). The tensors are not modified after their creation, so several threads can run `gemm` on the same `Weights` and `Acts` at the same time; the per-device copy of the weights is created under a lock. The message of a failed call is kept per thread.
- The encoders, the decoding and the scalar kernels use OpenMP threads where the library was built with them; `OMP_NUM_THREADS` sets the count. The number of threads never changes the result.
