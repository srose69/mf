# MultiFloat (MF)

[![Paper DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25727245-1682D4)](https://doi.org/10.5281/zenodo.25727245)
[![License: AGPL-3.0 or commercial](https://img.shields.io/badge/license-AGPL--3.0%20or%20commercial-blue)](COMMERCIAL.md)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![CUDA sm_61+](https://img.shields.io/badge/CUDA-sm__61%2B-76b900)

> **License:** AGPL-3.0 or a commercial license. A project under MIT, BSD or
> another permissive license that uses MF would have to be offered under the AGPL
> as a whole; if that is a problem, open an issue and ask for an exception
> ([LICENSE-EXCEPTIONS](LICENSE-EXCEPTIONS), [License](#license)). 
> Why AGPL? Because llama.cpp & ollama story. 

A floating-point-grade number format whose whole datapath is int8.

MF is a family of number formats whose values are small integers on a
piecewise-uniform grid, with integer kernels for them. A weight is a code that
decodes to a small integer; a dot product is int8 multiplies and int32 adds; the
only rounding is one, at the end of the accumulation, and it is integer too.
Weights take 4.27 bits per value, activations stay in the format from layer to
layer.

## Why integers

- **One datapath.** The inner loop of a product is an int8 dot product with an
  int32 accumulator (dp4a on CUDA devices, AVX2 integer instructions on the
  CPU). It has no per-element exponent, no alignment of mantissas, no
  normalization and no floating-point rounding. The formats pay for range with
  a table of steps and a scale per block, both of which are applied to block
  sums, not to elements.
- **Small hardware.** An int8 multiply-accumulate array is the smallest
  arithmetic unit that does useful work for a network. A floating-point unit of
  the same throughput needs the extra logic for exponents, alignment and
  rounding on every lane. Anything with int8 dot products can run the kernels:
  a GPU, a CPU, and an NPU, an FPGA or an ASIC that has no floating-point unit at
  all. The decoders are byte permutes and small tables.
- **Short code.** The kernels are the same few steps for every width: decode to
  int8, `dp4a`, weight the block sums, one rounding. The CPU, CUDA and scalar
  reference implementations are bit-identical, so the result does not depend on
  the device, the kernel or the thread count. That is a consequence of integer
  arithmetic, and it makes the kernels testable bit for bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mf_banner_dark.png">
  <img alt="The exact dot product of a BSMF4 weight row with an MF8-A activation row: int8 planes, int32 block sums, integer weighting, an accumulator of two int32 words, one rounding to MF16" src="assets/mf_banner_light.png">
</picture>

## What you get

- **Weight formats.** BSMF4, BSMF6 and BSMF8 with blocks of 8, 16 or 32 values,
  in profile U (no table) or profile Q (a step table fitted to the weights). The
  header-only core library (`mf::core`) holds the general MF tensors: MF4, MF6,
  MF8 and MF16 in both profiles, with a tensor exponent and an optional block
  multiplier, and multiplies any two of them exactly on the CPU and on CUDA.
  The C interface has them too (`mf_tensor_*`): the product of two tensors on
  the CPU or a CUDA device, and the product of MF-A activations and a weight
  tensor in any of the eight formats. A weight tensor without blocks runs on
  the integer kernels of both the CPU (AVX2) and CUDA, in profile U and in
  profile Q; one with blocks runs on the CPU.
- **Activation formats.** MF8-A and MF16-A: a scale byte per block of 32 values.
  The output of a product is MF16-A and the input of the next one as it is.
- **An exact product** `Y = X W^T`: integer accumulation, one rounding to MF16-A
  or MF16, or the exact 128-bit integers on request. GEMV is the same call with
  one row.
- **Three kernel families with one result:** AVX2 on the CPU, dp4a on CUDA
  devices of compute capability 6.1 and newer, and a scalar reference. The
  results are bit-identical.
- **Elementwise `add` and `mul`** of MF-A tensors: exact, rounded once into
  MF16-A.
- **Five ways in:** the Python package `mf`, tensor types for PyTorch
  (`mf.torch`), a C interface, C++ headers, a CMake package.

## Quick start

```
pip install multifloat               # the package mf, libmf inside
pip install "multifloat[torch]"      # with the PyTorch integration
```

The package installs as `multifloat` and imports as `mf` (Python 3.9 or newer,
NumPy). The wheel for Linux x86-64 (`manylinux`) holds the CPU kernels of every
format (AVX2 and FMA, checked at run time) and the CUDA kernels (sm_61, and the
PTX for newer devices; it needs the NVIDIA driver, not the toolkit). On any
other platform pip builds the package from the source (`pip install .` from a
checkout does the same): a C++23 compiler and CMake are needed, and the CUDA
kernels are built if `nvcc` is found.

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

`examples/quickstart.py` runs this and compares the result with the float
product. On a GPU, encode the weights for the device and name it in the call:

```python
if mf.has_cuda():
    wc = mf.Weights.encode(W, width=4, block=16, device="cuda")
    yc = mf.gemm(wc, x, device="cuda")          # the same bits as y
```

`mf.gemm(..., exact=True)` also returns the exact integer results.

### PyTorch

`Acts` and `Weights` are tensor types, not a quantization of floats: they hold
codes and scale bytes on a CPU or CUDA device, the product runs there on the
current stream, and one layer reads what the previous one wrote.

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

`x + y` and `x * y` of two `Acts` are the native operations of `mf.ops`.
`mf.torch.Linear` is the layer for models and `mf.torch.convert(model)` replaces
the eligible `torch.nn.Linear` layers. Other operations on these tensors raise
`NotImplementedError`: there is no silent trip through float.

### C

```c
#include <stdlib.h>
#include <mf/mf.h>

/* W: M x K floats, X: N x K floats, K % 32 == 0 */
mf_weights* w = NULL;
mf_weights_encode_f32(W, M, K, 4, 16, MF_LAYOUT_DWORD, MF_PROFILE_U, NULL, &w);

mf_acts_ref x = {malloc(N * mf_acts_code_stride(K, 16)),
                 malloc(N * mf_acts_scale_stride(K)), N, K, 16, MF_AUTO};
mf_acts_from_values(X, MF_F32, &x, NULL);       /* MF16-A, kx chosen from the data */

mf_acts_ref y = {malloc(N * mf_acts_code_stride(M, 16)),
                 malloc(N * mf_acts_scale_stride(M)), N, M, 16, 0};
mf_linear(w, &x, &y, MF_AUTO, NULL);            /* y is MF16-A */

mf_acts_to_values(&y, MF_F32, out, NULL);       /* out: N x M floats */
mf_weights_free(w);
```

Every call returns an `mf_status`; `mf_last_error()` gives the message. A `NULL`
`mf_options` means the CPU; with a CUDA device and a stream in it the buffers
are device pointers.

### C++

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

`mf/cuda.hpp` is the same product on a CUDA device (`mf::cuda::DeviceWeights`,
`DeviceActs`, `DeviceResult`, `mf::cuda::Gemm`). Installed, the library is a
CMake package:

```cmake
find_package(mf REQUIRED)
target_link_libraries(app PRIVATE mf::mf)       # also mf::shared and mf::core
```

## The formats

A code of width `w` is a sign bit and a magnitude index `m`. The index splits
into a range `G = m / R` and a position `J = m % R`; a table of steps `D[G]`
gives the lattice integer `K = A[G] + J D[G]` with `A[g + 1] = A[g] + R D[g]`,
and the value is `±K 2^-h`.

| format | codes | ranges × positions | knee | largest `K` | `h` |
|---|---|---|---|---|---|
| MF4 | 8 | 4 × 2 | 6 | 8 | 1 |
| MF6 | 32 | 8 × 4 | 20 | 42 | 3 |
| MF8 | 128 | 16 × 8 | 72 | 182 | 5 |
| MF16 | 32 768 | 32 × 1024 | 17 408 | 48 126 | 13 |

Profile U needs no table: `K = m + max(0, m - m0)`, step 1 up to the knee `m0`
and step 2 above it. Profile Q stores the step table in the tensor header.

| tensor | what it is | bits per value |
|---|---|---|
| BSMF4, BSMF6, BSMF8 | MF codes, a 4-bit relative code per block, an 8-bit code per row, a float32 tensor scale | 4.266, 6.266, 8.266 (blocks of 16) |
| MFW4, MFW6, MFW8, MFW16 | MF codes and one exponent per tensor, no block scale | 4, 6, 8, 16 |
| MF8-A | MF8 codes, one scale byte per block of 32 values | not in the comparison |
| MF16-A | MF16 codes, one scale byte per block of 32 values | 16.25 |

The sizes are those of the comparison below, which includes the scale metadata.
The same gradient goes through every format; INT is a signed symmetric integer
of the same width with one global scale.

![One RGB gradient through BSMF4, BSMF6, BSMF8, MF16-A, MF-U, MF-Q and INT of the widths 4, 6, 8 and 16](assets/RGB_BSMF_MFU_MFQ_INT.png)

The formats, the arithmetic and the byte layouts are described in the paper,
[*MultiFloat: Piecewise-Uniform Number Formats for Low-Precision Inference*](https://doi.org/10.5281/zenodo.25727245)
(source, data and scripts: [srose69/mf-paper](https://github.com/srose69/mf-paper)).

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

## Build

Requirements: Linux on x86-64 with AVX2 and FMA for the CPU kernels, CMake 3.24
or newer, a C++ compiler that accepts C++23 (GCC 13, Clang 18 and icpx do; the
headers themselves need C++17), Ninja for the presets. CUDA is optional: `nvcc`
and a device of compute capability 6.1 or newer. OpenMP is used when found.

```
cmake --preset release           # CPU, and CUDA if a CUDA compiler works
cmake --build --preset release
ctest --preset release
cmake --install build/release --prefix /usr/local
```

The presets name `g++-14`; for another compiler configure by hand with
`cmake -S . -B build -DCMAKE_CXX_COMPILER=<compiler>`.

| option | meaning |
|---|---|
| `MF_WEIGHTS` | BSMF formats with kernels: `all`, `none`, or a list such as `bsmf4_b16;bsmf8_b32` |
| `MF_ACTS` | activation formats with kernels: `all`, `mf8a`, `mf16a` |
| `MF_CUDA` | `AUTO`, `ON`, `OFF` |
| `MF_NATIVE` | compile for the CPU of the build machine (`-march=native`) |
| `MF_SANITIZE` | sanitizers, for example `address,undefined` |
| `MF_BUILD_TESTS`, `MF_BUILD_BENCH`, `MF_INSTALL` | tests, benchmarks, install rules |
| `MF_MUTATE`, `MF_PROBE` | test builds with a deliberate fault, and probe builds of the CUDA kernels |

A build with one format holds the kernel of that format and no other. The
presets are `release`, `cpu`, `icpx`, `debug`, `san`, `mutate-*` and `probe-*`
(`CMakePresets.json`). For the wheel, `CUDACXX` and `CUDAHOSTCXX` select the
compiler, `CMAKE_ARGS="-DMF_CUDA=OFF"` builds without CUDA and
`CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=61;86"` selects the devices that get
machine code. The wheel needs a CUDA driver, not a CUDA toolkit.

## Tests and benchmarks

The release preset has 39 tests (with CUDA; the `cpu` preset leaves out the
CUDA ones). Every one checks results bit for bit against a scalar reference or
against exact integers in Python: codecs, every code times every code, the CPU
and CUDA kernels, the C interface, the package and `mf.torch`. The `san` preset
runs the CPU tests under AddressSanitizer and UBSan. The `mutate-*` presets
build the library with a deliberate fault, and their tests must fail.

`bench/` holds `bench_cpu` and `bench_cuda` (the BSMF kernels, with the
activation width and the output format as arguments), the benchmarks of the core
library and `probe_cuda`. They build with the project and print the timings of
the machine they run on. `helpers/cuda/` has diagnostic tools that read the
compiled CUDA kernels and tell what limits each one: registers, resident CTAs,
bytes moved, use of the DRAM and dp4a peaks. See [usage/testing.md](usage/testing.md).

## Repository

```
include/mf/            public headers: formats, encoders, the product, MF-A tensors
include/mf/core/       the core MF library: all formats in both profiles, exact GEMV and GEMM
kernels/cpu/intel/     CPU kernels: formats (MF elements, BSMF), math, GEMM driver
kernels/cuda/          CUDA kernels: formats, dp4a GEMM and GEMV, codec, operations
kernels/reference/     scalar reference of every kernel
src/                   libmf: encoders, C interface, CUDA host code
python/mf/             the Python package and mf.torch
tests/  bench/         tests and benchmarks
helpers/               diagnostic tools for the CUDA kernels
examples/              a quick start in Python
usage/                 the documentation pages
TODO.md                what the library does not do yet
```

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
