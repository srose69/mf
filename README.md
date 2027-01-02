# MultiFloat (MF)

[![Paper DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25727245-1682D4)](https://doi.org/10.5281/zenodo.25727245)
[![License: AGPL-3.0 or commercial](https://img.shields.io/badge/license-AGPL--3.0%20or%20commercial-blue)](COMMERCIAL.md)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![CUDA sm_61+](https://img.shields.io/badge/CUDA-sm__61%2B-76b900)

License: AGPL-3.0-only or a commercial license, see [License](#license).

MF is a set of number formats for neural network weights and activations in 4, 6, 8 and 16 bits, with
the kernels that multiply them. A value is a small integer on a fixed grid, so a matrix product is an
exact integer sum that is rounded once, at the end.

Weights get a scale on two levels (BSMF): one 8-bit code per row and a 4-bit relative code per block
of 8, 16 or 32 values. With blocks of 16 the scales cost about 0.25 bits per value: every 16 weights
have a scale of their own at the size that a format with one 8-bit scale pays for a block of 32. The
CPU, CUDA and scalar reference kernels return the same bits.

## The result

Error of 4-bit weight formats on the weight tensors of one decoder layer of Qwen3.5-0.8B: mean SQNR
(signal-to-quantization-noise ratio) in dB, higher is better. Bits per value include all scales.

| format | scales | bits per value | mean SQNR, dB |
|---|---|---|---|
| MXFP4 | block 32, E8M0 | 4.250 | 18.63 |
| **BSMF4, block 16** | 8-bit row code, 4-bit block code | 4.252 | 21.92 |
| NVFP4 | block 16, E4M3 and FP32 | 4.500 | 20.49 |
| llama.cpp Q4_0 | block 32, FP16 scale | 4.500 | 20.92 |
| llama.cpp Q4_K | blocks of 32 in 256, 6-bit scale and min | 4.500 | 22.64 |
| **BSMF4, block 8** | 8-bit row code, 4-bit block code | 4.502 | 23.42 |

At 6 bits, BSMF6 with blocks of 16 reaches 34.55 dB at 6.252 bits; MXFP6 reaches 30.84 dB at 6.250.
At 8 bits, BSMF8 with blocks of 16 reaches 46.67 dB at 8.252 bits; Q8_0 of llama.cpp reaches 45.02 dB
at 8.500 and MXFP8 with its scale rounded up 31.49 dB at 8.250.

This is the error of the weights, not the quality of a model. Speed, measured with the library at tag
`v1.0` on a benchmark matrix of 14336 × 4096 and one MF8-A activation vector, not on a model: BSMF4
with blocks of 16 reads 124 GB/s of weight bytes on a Tesla P4 (148 GB/s measured read bandwidth) and
74 GB/s on an Intel Core i5-14600KF; higher is better.

Method, all formats and the activations: the paper,
[*MultiFloat: Piecewise-Uniform Number Formats for Low-Precision Inference*](https://doi.org/10.5281/zenodo.25727245)
(source, data and scripts: [srose69/mf-paper](https://github.com/srose69/mf-paper)).

## How it works

**A grid of small integers.** A code is a sign and a position on a piecewise-uniform grid: the grid is
cut into ranges and each range has a constant step. MF4 decodes to integers up to 8, MF8 up to 182.
The formats pay for range with a table of steps and a scale per block, not with an exponent in every
value.

**A scale on two levels.** Every block of weights has its own scale, stored as a short code relative
to its row:

```
tensor   one float32 scale
row      one 8-bit scale code
block    one 4-bit code per 8, 16 or 32 values, relative to the row
value    the MF code: a sign and a position on the grid
```

**One rounding.** The inner loop of a product is an int8 dot product with an int32 accumulator (dp4a
on CUDA devices, AVX2 integer instructions on the CPU). It has no per-element exponent, no alignment
of mantissas, no normalization and no floating-point rounding. The CPU kernels can fold the relative
scale into integer weights; CUDA weights the integer block sums. Neither path uses floating-point
accumulation. The output is rounded once, at the end, and that rounding is integer too.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mf_banner_dark.png">
  <img alt="The exact dot product of a BSMF4 weight row with an MF8-A activation row: int8 planes, int32 block sums, integer weighting, an accumulator of two int32 words, one rounding to MF16" src="assets/mf_banner_light.png">
</picture>

The kernels are the same few steps for every width: decode to int8, `dp4a`, weight the block sums, one
rounding. The result does not depend on the device, the kernel or the thread count, so the kernels are
testable bit for bit. The arithmetic can be implemented on devices with int8 dot products, including
an NPU, FPGA or ASIC without floating-point units.

## Quick start

```
pip install multifloat               # the package mf, libmf inside
pip install "multifloat[torch]"      # with the PyTorch integration
```

The package installs as `multifloat` and imports as `mf` (Python 3.9 or newer, NumPy 1.22 or newer).
The wheel is for Linux x86-64; see [Where it runs](#where-it-runs).

```python
import numpy as np
import mf

W = np.random.default_rng(0).laplace(size=(256, 1024)) * 0.02   # M x K weights
X = np.random.default_rng(1).standard_normal((8, 1024))         # N x K inputs

w = mf.Weights.encode(W, width=4, block=16)     # BSMF4, blocks of 16
x = mf.Acts.encode(X, width=16)                 # MF16-A
y = mf.gemm(w, x)                               # Y = X W^T, exact, one rounding
y.values                                        # float32, N x M
```

`examples/quickstart.py` runs this and compares the result with the float product. On a GPU, encode
the weights for the device and name it in the call:

```python
if mf.has_cuda():
    wc = mf.Weights.encode(W, width=4, block=16, device="cuda")
    yc = mf.gemm(wc, x, device="cuda")          # the same bits as y
```

`mf.gemm(..., exact=True)` also returns the exact integer results.

### PyTorch

`Acts` and `Weights` are tensor types, not a quantization of floats: they hold codes and scale bytes
on a CPU or CUDA device, the product runs there on the current stream, and one layer reads what the
previous one wrote.

```python
import torch
import mf.torch as mft

w1 = mft.Weights.from_float(linear1.weight, width=4, block=16)
w2 = mft.Weights.from_float(linear2.weight, width=4, block=16)

x = mft.Acts.from_float(h, width=16)            # MF16-A
y = torch.nn.functional.linear(x, w1)           # MF16-A
z = torch.nn.functional.linear(y, w2)           # MF16-A
out = z.to(torch.bfloat16)                      # a cast, as between any two types
```

`x + y`, `x * y`, activations, `mf.ops.swiglu`, softmax and `rms_norm` of `Acts` are the native
operations of `mf.ops`, also in C (`mf_swiglu`, ...) and C++. `mf.torch.Linear` is the layer for
models and `mf.torch.convert(model)` replaces the eligible `torch.nn.Linear` layers. Other operations
on these tensors raise `NotImplementedError`: there is no silent trip through float.

<details>
<summary><b>C</b></summary>

```c
#include <stdlib.h>
#include <mf/mf.h>

/* W: M x K, X: N x K, out: N x M; positive shapes, K % 32 == 0. */
mf_status infer(const float* W, const float* X, size_t M, size_t K, size_t N,
                float* out) {
  mf_weights* w = NULL;
  mf_acts_ref x = {malloc(N * mf_acts_code_stride(K, 16)),
                   malloc(N * mf_acts_scale_stride(K)), N, K, 16, MF_AUTO};
  mf_acts_ref y = {malloc(N * mf_acts_code_stride(M, 16)),
                   malloc(N * mf_acts_scale_stride(M)), N, M, 16, 0};
  mf_status status = MF_ERROR_MEMORY;
  if (!x.codes || !x.scales || !y.codes || !y.scales) goto cleanup;
  status = mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD,
                                 MF_PROFILE_U, NULL, &w);
  if (status != MF_OK) goto cleanup;
  status = mf_acts_from_values(X, MF_F32, &x, NULL);
  if (status != MF_OK) goto cleanup;
  status = mf_linear(w, &x, &y, MF_AUTO, NULL); /* y: MF16-A */
  if (status != MF_OK) goto cleanup;
  status = mf_acts_to_values(&y, MF_F32, out, NULL);
cleanup:
  mf_weights_free(w);
  free(x.codes); free(x.scales);
  free(y.codes); free(y.scales);
  return status;
}
```

Fallible operations return an `mf_status`; `mf_last_error()` gives their message.
The example returns `MF_ERROR_MEMORY` directly if its own allocation fails. A `NULL` `mf_options`
means the CPU; with a CUDA device and a stream in it the buffers are device pointers.

</details>

<details>
<summary><b>C++ and CMake</b></summary>

```cpp
#include <mf/encode.hpp>
#include <mf/gemm.hpp>

std::vector<uint8_t> wb = mf::EncodeBsmf(W, M, K, 4, 16,
                                         mf::BsmfOptions{mf::Layout::kDword});
std::vector<uint8_t> xb = mf::EncodeMf16a(X, N, K);
const mf::BsmfView w = mf::ParseBsmf(wb.data(), wb.size());
const mf::ActView x = mf::ParseAct(xb.data(), xb.size());

const int ko = mf::SuggestKo(w, x, mf::Output::kMf16a);
const mf::Mf16aResult y = mf::GemmMf16a(w, x, ko);
const std::vector<float> values = y.Decode();   // N x M
```

`mf/cuda.hpp` is the same product on a CUDA device (`mf::cuda::DeviceWeights`, `DeviceActs`,
`DeviceResult`, `mf::cuda::Gemm`). Installed, the library is a CMake package:

```cmake
find_package(mf REQUIRED)
target_link_libraries(app PRIVATE mf::mf)       # also mf::shared and mf::core
```

</details>

## What you get

| | |
|---|---|
| weight formats | BSMF4, BSMF6 and BSMF8 with blocks of 8, 16 or 32 values, in profile U (no table) or profile Q (a step table fitted to the weights) |
| activation formats | MF8-A and MF16-A: a scale byte per block of 32 values. The output of a product is MF16-A and the input of the next one as it is |
| the product | `Y = X W^T`, exact: integer accumulation, one rounding to MF16-A or MF16, or the exact 128-bit integers on request. GEMV is the same call with one row |
| operations on MF-A tensors | exact elementwise `add` and `mul`, and native integer implementations of activations, division, powers, softmax and RMSNorm. Nonlinear functions use deterministic integer approximations |
| kernels | AVX2 on the CPU, dp4a on CUDA devices of compute capability 6.1 and newer, and a scalar reference. The results are bit-identical |
| interfaces | the Python package `mf`, tensor types for PyTorch (`mf.torch`), a C interface, C++ headers, a CMake package |
| core library | header-only (`mf::core`), the general MF tensors: MF4, MF6, MF8 and MF16 in both profiles, with a tensor exponent and an optional block multiplier. It multiplies any two of them exactly on the CPU and on CUDA |
| general tensors in C | `mf_tensor_*`: the product of two tensors on the CPU or a CUDA device, and the product of MF-A activations and a weight tensor in any of the eight formats. A weight tensor without blocks runs on the integer kernels of both the CPU (AVX2) and CUDA, in profile U and in profile Q; one with blocks runs on the CPU |

## Where it runs

- **Linux x86-64.** The published 3.1.0 wheel (`manylinux_2_26` / `manylinux_2_28`, glibc 2.26 or
  newer) holds the CPU kernels of every format (AVX2 and FMA, checked at run time) and the CUDA
  kernels. BSMF/MFW products have a scalar fallback, while some core MF tensor operations require AVX2
  and FMA when built with those instructions ([C API status codes](usage/c-api.md#status-codes)).
- **NVIDIA GPUs** of compute capability 6.1 and newer (sm_61, and the PTX for newer devices). The
  wheel needs the NVIDIA driver, not the toolkit.
- **Anything else is a source build.** No prebuilt macOS or Windows wheels are provided; the supported
  build/test platform is Linux. See [build requirements](usage/build.md#requirements). Hardware other
  than x86-64 and NVIDIA CUDA needs a port.

What it does not do yet:

- **No published converted models and no model quality figures.** MF is a library of formats and kernels. The
  paper measures the error of the weights and of the output of one layer, not a complete model.
- **No CUDA Graphs in `mf.torch`.** It runs in eager mode; its cached linear workspace rejects CUDA
  Graph capture. The C++ CUDA interface supports caller-owned workspace for linear products. See
  [CUDA Graphs](usage/torch.md#cuda-graphs).
- The rest is in [the roadmap](TODO.md).

## The formats

A code of width `w` is a sign bit and a magnitude index `m`. The index selects a range and a position
inside it; every range has its own step, and the code decodes to a lattice integer `K`. The value is
`±K 2^-h`.

| format | magnitude indices per sign | ranges × positions | knee | largest `K` | `h` |
|---|---|---|---|---|---|
| MF4 | 8 | 4 × 2 | 6 | 8 | 1 |
| MF6 | 32 | 8 × 4 | 20 | 42 | 3 |
| MF8 | 128 | 16 × 8 | 72 | 182 | 5 |
| MF16 | 32 768 | 32 × 1024 | 17 408 | 48 126 | 13 |

Profile U needs no table: `K = m + max(0, m - m0)`, step 1 up to the knee `m0` and step 2 above it.
Profile Q stores the step table in the tensor header. In general the index splits into a range
`G = m / R` and a position `J = m % R`; a table of steps `D[G]` gives `K = A[G] + J D[G]` with
`A[g + 1] = A[g] + R D[g]`.

| tensor | what it is | bits per value |
|---|---|---|
| BSMF4, BSMF6, BSMF8 | MF codes, a 4-bit relative code per block, an 8-bit code per row, a float32 tensor scale | 4.266, 6.266, 8.266 (blocks of 16) |
| MFW4, MFW6, MFW8, MFW16 | MF codes and one exponent per tensor, no block scale | 4, 6, 8, 16 |
| MF8-A | MF8 codes, one scale byte per block of 32 values | not in the comparison |
| MF16-A | MF16 codes, one scale byte per block of 32 values | 16.25 |

The sizes include the scale metadata; the exact size depends on shape and padding. The same gradient
goes through every format; INT is a signed symmetric integer of the same width with one global scale.

![One RGB gradient through BSMF4, BSMF6, BSMF8, MF16-A, MF-U, MF-Q and INT of the widths 4, 6, 8 and 16](assets/RGB_BSMF_MFU_MFQ_INT.png)

The formats, the arithmetic and the byte layouts are described in the
[paper](https://doi.org/10.5281/zenodo.25727245) and in [usage/formats.md](usage/formats.md).

## Documentation

| page | what is in it |
|---|---|
| [usage/formats.md](usage/formats.md) | the formats and profiles, byte layouts, how to choose a width and a block |
| [usage/python.md](usage/python.md) | the package `mf`: tensors, `gemm`, `mf.ops` |
| [usage/torch.md](usage/torch.md) | `mf.torch`: `Acts`, `Weights`, `Linear`, `convert` |
| [usage/c-api.md](usage/c-api.md) | the C interface, `include/mf/mf.h` |
| [usage/cpp.md](usage/cpp.md) | the C++ headers, the CPU and CUDA products, `find_package` |
| [usage/cuda.md](usage/cuda.md) | the CUDA path: devices, streams, device tensors, options |
| [usage/build.md](usage/build.md) | CMake options, presets, installing, environment, the wheel |
| [usage/testing.md](usage/testing.md) | the tests, mutation builds, benchmarks, diagnostic helpers |

`examples/` has the quick start in Python, and forward, compare and bench of a Llama-architecture
model, and training. The map of the repository is in [AGENTS.md](AGENTS.md).

## Build

A source build needs CMake 3.24 or newer and a C++23 compiler with 128-bit integers (GCC 13, Clang 18
and icpx do; the headers themselves need C++17). CUDA is optional: `nvcc` is used if found.

```
cmake --preset release           # CPU, and CUDA if a CUDA compiler works
cmake --build --preset release
ctest --preset release
cmake --install build/release --prefix /usr/local
```

The presets name `g++-14`; for another compiler configure by hand with
`cmake -S . -B build -DCMAKE_CXX_COMPILER=<compiler>`. The CMake options, the presets, restricted
builds and the wheel's environment variables are in [usage/build.md](usage/build.md).

## Tests and benchmarks

Numerical tests compare bits, not tolerances: the kernels against a scalar reference, the reference
against exact integers in Python, the device against the host. The `san` preset runs the CPU tests
under AddressSanitizer and UBSan; the `mutate-*` presets build the library with a deliberate fault,
and their tests must fail. CI also checks restricted wheels through NumPy and PyTorch. The tests, the
benchmarks (`bench/`) and the CUDA diagnostic tools (`helpers/cuda/`): [usage/testing.md](usage/testing.md).

## Citation

If you use MF or BSMF, please cite the paper (`CITATION.cff`):

```bibtex
@misc{mf2026,
  title        = {{MultiFloat}: Piecewise-Uniform Number Formats for Low-Precision Inference},
  author       = {Ivan K. (Simple Rose)},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.25727245}
}
```

## License

Two licenses, your choice:

- **[GNU AGPLv3](LICENSE)** (`AGPL-3.0-only`). A program that uses the library,
  and a service that lets users interact with it over a network, must offer its
  source under the same license.
- **A commercial license** (`LicenseRef-MF-Commercial`) for use without those
  obligations, for example in a proprietary product or service. It is a written
  agreement with the copyright holder; see [COMMERCIAL.md](COMMERCIAL.md).

Every source file carries the SPDX expression `AGPL-3.0-only OR
LicenseRef-MF-Commercial`. The versions up to 2.0.0 were released under Apache
License 2.0 with the LLVM exception and stay under it. See `NOTICE`.

**If your project is under MIT, BSD, Apache-2.0 or another permissive license,**
note that the AGPL applies to a program that includes or links the library as a
whole: it would have to be offered under the AGPL. That is not meant to keep
open-source projects out. If it gets in your way, **just open an issue** titled
"License exception: <project>"; the exceptions that are granted are listed in
[LICENSE-EXCEPTIONS](LICENSE-EXCEPTIONS).
