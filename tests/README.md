# Tests

Every test is a ctest test and a step of the CMake target `check`. A test of the
kernels of one weight format links the objects of that format alone, so a change
of `kernels/<arch>/.../bsmf<W>` runs the tests of BSMF<W> again and no others.
The numerical tests need every weight and activation format (`MF_WEIGHTS=all`,
`MF_ACTS=all`). `install_smoke` also runs in restricted builds when
`MF_INSTALL=ON`, without sanitizers or mutations. It installs into a private
build-tree prefix, builds independent C / C++ shared, static and core consumers,
checks that shared/core discovery needs no OpenMP or CUDA toolkit, rejects a
C-only static consumer, and checks BSMF selection and every MFW width/profile
against the scalar reference (including rejected activation formats).

```
cmake --preset release
cmake --build --preset release
ctest --preset release                       # all tests
cmake --build --preset release --target check   # the tests whose inputs changed
```

The presets `cpu` (no CUDA) and `san` (AddressSanitizer and UBSan, CPU only) run
the same tests.

| Test | Checks |
|---|---|
| `install_smoke` | installed package, C-only shared linking, dependency discovery, consumer macros and restricted BSMF / MFW products |
| `core_t_*`, `core_crosscheck`, `core_t_cuda` | the core library `include/mf/core`: codecs, conversion, quantizers, GEMV and GEMM against exact 128-bit integers; every code against a Python decoder |
| `formats_t_bsmf` | the BSMF format: both layouts, `Relayout`, the parser, profile Q, the encoder |
| `cpu_t_encode_search` | the search of the BSMF encoder: AVX2 and scalar kernels bit for bit, the nearest node, the bounds against the plain search over 16 codes |
| `cpu_t_gemm_bsmf<W>`, `cpu_t_mul_bsmf<W>` | the CPU kernels (profile U and profile Q) against the scalar reference; every code times every code |
| `cpu_t_gemm_mfw<W>` | the CPU kernels of the MF weights without blocks (both profiles) against the scalar reference; every code times every code |
| `cpu_t_ops`, `cpu_t_pair` | the operations on MF-A tensors; the MF16x2-A pair against floating point |
| `formats_t_mfw` | the MFW format: both layouts, `RelayoutMfw`, the parser, the lattices |
| `cuda_t_gemm_bsmf<W>`, `cuda_t_mf16a`, `cuda_t_codec` | the CUDA kernels, the device helpers and the device codec against the host |
| `cuda_t_mfw` | the CUDA kernels of the MF weights without blocks against the scalar reference |
| `cuda_t_capi_tensor` | the C interface of the MF tensors on a CUDA device against the CPU |
| `cuda_t_pieces` | host-side partitioning at the CUDA grid.y limit, without a device |
| `capi_t_capi` | the C interface |
| `capi_t_tensor` | the MF tensors of the C interface |
| `python_t_bsmf`, `python_t_encode`, `python_selftest_*` | the kernels and the encoders against exact Python integers |
| `python_t_package`, `python_t_torch` | the package `mf` and `mf.torch` |

CI also builds restricted CPU wheels via `CMAKE_ARGS` (`none` / MF8-A and
`bsmf4_b16` / MF16-A). `python/t_restricted.py` checks installed NumPy and
PyTorch products and `MF_ERROR_NOT_BUILT` for absent pairs; it is separate
from the full-format numerical suite.

The cases of a test run in parallel (`support/harness.hpp`, `support/harness.py`).
`MF_TEST_THREADS` sets the number of cases in flight, `MF_TEST_INNER` the
threads of the kernels in each (2 by default). Run a CUDA test on one device
with `CUDA_VISIBLE_DEVICES=<id>`.

The release, CPU and sanitizer presets run one test at a time because each
test already uses the available cores. `ctest -j` overrides this choice.
On Linux the sanitizer build preloads ASan and libstdc++ for the Python tests;
leak detection is disabled for these Python processes only.

`cuda_t_gemm_bsmf<W>` takes `shape=<tag>`, `block=<b>` and `profile=<u|q>` to
run one kind of case.

## Mutation runs

A mutation run builds the library with a deliberate fault. Its tests must fail.

| Preset | Fault |
|---|---|
| `mutate-a-gt` | a strict comparison at the boundary of the MF16-A scale rule |
| `mutate-a-mu` | the MF16-A scale mantissa rounded down |
| `mutate-d16` | the MF4 plane sums merged before the 16-bit product |
| `mutate-hold` | the MF16-A GEMV kernel never releases its sums |

```
cmake --preset mutate-a-gt
cmake --build --preset mutate-a-gt
ctest --preset mutate-a-gt
```
