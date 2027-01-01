# Testing, benchmarks and checks

Products and MF-A add/mul accumulate exact integers and round once, so their
tests compare bits, not tolerances: the kernels against a scalar reference,
the scalar reference against exact integers computed in Python, and the device
against the host. Nonlinear functions use deterministic integer approximations:
cross-backend results must agree, while mathematical approximation error is
checked separately. A change that makes a result depend on the device, the
kernel or the thread count fails the determinism checks. This page describes
the tests, the mutation builds, the
benchmarks, the CUDA diagnostic helpers and the static checks. The build options
are in [build.md](build.md); the interfaces under test are in
[c-api.md](c-api.md), [cpp.md](cpp.md), [cuda.md](cuda.md), [python.md](python.md)
and [torch.md](torch.md).

## Running the tests

```
cmake --preset release
cmake --build --preset release
ctest --preset release                              # all tests
cmake --build --preset release --target check       # the tests whose inputs changed
```

Every test is a ctest test and a step of the target `check`. A step of `check`
runs again only when one of its dependencies (the test program, the library, the
Python files) has changed since its last successful run. The `release`, `cpu`
and `san` test presets run one test at a time (cases inside a test run in parallel)
and print the output of a failing test; mutation presets use 16 jobs. Select tests by name with
`ctest --preset release -R <regex>`; the test programs are also ordinary
executables in `build/<preset>/tests/`.

The presets `cpu` (no CUDA) and `san` (AddressSanitizer and UBSan, CPU only) run
the same tests. The CUDA tests exist only in a build with CUDA and need a device
of compute capability 6.1 or newer.

The numerical tests need every weight and activation format. A build with
`MF_WEIGHTS` or `MF_ACTS` restricted leaves out that suite and says so at
configure time. `install_smoke` also runs in restricted builds when
`MF_INSTALL=ON`, without sanitizers or mutations: it checks independently
configured installed C/C++ consumers, dependency discovery, format macros,
BSMF selection and all MFW widths/profiles against the scalar reference.

| Variable | Effect |
|---|---|
| `MF_TEST_THREADS` | the number of cases in flight in a test (default: all hardware threads) |
| `MF_TEST_INNER` | the OpenMP threads of the kernels inside each case (default 2, so the thread partitions are exercised) |
| `CUDA_VISIBLE_DEVICES` | the device of a CUDA test; run a CUDA test on one device |
| `MF_LIBRARY`, `PYTHONPATH` | for the Python tests run by hand (below) |

`cuda_t_gemm_bsmf<W>` takes `shape=<tag>`, `block=<b>` and `profile=<u|q>` to run
one kind of case, for instance `CUDA_VISIBLE_DEVICES=0 build/release/tests/cuda_t_gemm_bsmf4 block=16 profile=u`.
Cases run in parallel inside a test, each with its own random generator seeded
from the test and the case index, so a case sees the same data at any thread
count.

## The tests

| Test | Checks |
|---|---|
| `install_smoke` | installed shared/static/core targets; C-only projects without CXX or toolkit discovery; BSMF selection and unrestricted MFW widths |
| `core_t_*`, `core_crosscheck`, `core_t_cuda` | the core library `include/mf/core`: codecs, conversion, quantizers, GEMV and GEMM against exact 128-bit integers; every code against a Python decoder |
| `formats_t_bsmf` | the BSMF format: both layouts, `Relayout`, the parser, profile Q, the encoder |
| `cpu_t_gemm_bsmf<W>`, `cpu_t_mul_bsmf<W>` | the CPU kernels, for weights of profile U and of profile Q with random step tables, against the scalar reference; every code times every code against the definition of the products |
| `cpu_t_gemm_mfw<W>` | the CPU kernels of the MF weights without blocks of width 4, 6, 8 and 16, in both profiles, against the scalar reference: exact sums, MF16 and MF16-A outputs at every height of the scale rule, the layout `kLane`, long rows; every code times every code against the definition of the products |
| `cpu_t_mf16_consistency` | the MF16 rounding of the BSMF kernels against the encoder of the core library: same nodes, same ties toward the smaller magnitude, same saturation |
| `cpu_t_ops`, `cpu_t_pair` | the operations on MF-A tensors; the MF16x2-A pair against floating point |
| `cuda_t_gemm_bsmf<W>`, `cuda_t_mf16a`, `cuda_t_codec` | the CUDA kernels, the device helpers and the device codec against the host: bit-identical exact results, MF16 codes and MF16-A codes and scale bytes, every rows-per-warp value, the GEMM tile at every token count, the scale rule at its boundary, long and saturated rows |
| `cuda_t_mfw` | the CUDA kernels of the MF weights without blocks, both profiles, all four widths and both activation formats, against the scalar reference: exact sums, MF16 and MF16-A codes, every number of activation rows, both layouts, pieces of the 32-bit indexing, saturated rows |
| `cuda_t_capi_tensor` | `mf_tensor_linear` on device memory against the CPU for every format, `mf_tensor_gemm` and `mf_tensor_gemm_acts` on a device against the CPU (tensors, flags, MF16-A codes and scale bytes at a given and at the automatic exponent, with and without blocks), the errors of a device |
| `formats_t_mfw` | the MFW format: both layouts, `RelayoutMfw`, the parser, the lattices of both profiles against the core library |
| `capi_t_capi` | the C interface, from a C99 program |
| `capi_t_tensor` | the MF tensors of the C interface: quantizers and values, the exact product against sums in double, coefficients, blocks, flags, `mf_tensor_linear` against the encoding of exact sums, errors |
| `python_t_bsmf`, `python_t_encode` | the kernels and the encoders, through the C interface, against exact Python integers and the Python reference encoders: the activation encoders byte for byte, the BSMF encoder with the same header, tensor scale and steps, row codes within two steps of the reference's and a squared error within a tolerance of it |
| `cpu_t_encode_search` | the search of the BSMF encoder: the AVX2 kernels and the scalar ones give the same bits, the nearest node is the lattice's for profile U and for tables of profile Q, and the search that skips codes picks what the plain search over 16 codes picks |
| `python_selftest_mxref`, `python_selftest_bsmf_bytes` | the Python reference implementations (the MXFP4 / NVFP4 schemes, the BSMF byte format) against their own definitions; they do not load the library |
| `python_t_package`, `python_t_torch` | the package `mf` and `mf.torch` |

### Python tests

They need a Python 3 with NumPy, found at configure time (`Python3_EXECUTABLE`);
without one the Python tests are left out with a message. `python_t_torch` is
defined only if `import torch` works in that interpreter. They are scripts, run
by ctest with the library of the build; by hand, from the repository root:

```
MF_LIBRARY=build/release/libmf.so PYTHONPATH=python python3 tests/python/t_package.py
MF_LIBRARY=build/release/libmf.so python3 tests/reference/t_bsmf.py
```

`MF_LIBRARY` names the library under test. `tests/reference` holds the Python
reference: the BSMF byte format (`bsmf_bytes.py`: encoder, decoder, the exact
integer value of every element), exact-fraction models of the MF16-A output rule,
the reference block-scaled schemes and value sets used for comparisons, and the
independent decoder that checks every code of the core library. The heavier
scripts spread their cases over worker processes.

## Mutation builds

A mutation build compiles the library with one deliberate fault. Its tests must
fail: the build proves that the test suite can see that fault. It does not prove
the library correct; it measures the tests.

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

The scale-rule faults are also in the code that the kernels of the MF weights
without blocks use, but the mutation builds run only the BSMF tests, not
`cuda_t_mfw` or `cpu_t_gemm_mfw<W>`: a fault in the kernels of those weights
is not measured by them. In these builds the only tests are the CUDA kernel
tests of the weight widths (4, 6, 8; width 4 only for `mutate-d16`), and for the
two scale-rule faults the Python test `python_t_bsmf` against the mutated
library. Each is marked as expected to
fail, so `ctest` reports it as passed when the test fails; the `check` target
runs the same commands and stops with "the mutation was not caught" if a test
passes. A mutation build needs CUDA and a GPU (`MF_CUDA=ON`), and its library must
never be installed or used.

## Benchmarks

The benchmarks are built with `MF_BUILD_BENCH` (on by default at top level) into
`build/<preset>/bench/`. Run them on a quiet machine; the CPU ones use all
threads unless `OMP_NUM_THREADS` says otherwise, the CUDA ones one device chosen
with `CUDA_VISIBLE_DEVICES`.

| Program | Measures | Arguments |
|---|---|---|
| `bench_cpu` | the CPU kernels of BSMF weights, or of MF weights without blocks, against MF8-A or MF16-A activations: GEMV and GEMM, `K = 4096`; prints milliseconds, GB/s of weight payload read and Gop/s (a multiply-add counts as 2) | `[8\|16] [A] [Q] [mfw] [w=LIST] [b=LIST] [n=LIST] [m=LIST]`: the activation bits (8 by default), `A` for the MF16-A output instead of static MF16, `Q` for weights of profile Q with a random step table instead of profile U, `mfw` for MF weights without blocks (widths 4, 6, 8, 16) instead of BSMF, and comma lists that restrict the widths, blocks, activation rows and weight rows |
| `bench_cuda` | the same on the GPU (microseconds; the device and its peak DRAM bandwidth are printed) | the same arguments |
| `probe_cuda` | one product on random tensors, as a JSON line, or the DRAM and `dp4a` ceilings of the GPU; used by `helpers/cuda` | `--w --b --x --out --m --n --k [--reps --once --tile-only --rows-per-warp --profile]`, `--calibrate dram\|dp4a` |
| `bench_core_cpu` | the core library kernels: GEMV in GB/s of weights, GEMM in Gop/s | `[all\|gemv\|gemm\|skinny]` |
| `bench_core_quant` | quantizer throughput in Melem/s on a 4096 x 4096 tensor | none |
| `bench_core_multi` | the decode-once multi-vector kernel against the tiled GEMM for small token counts (built when AVX2 is) | none |
| `bench_core_cuda` | the core library GPU kernels, GEMV and GEMM | environment `MF_BLOCK` (block size) and `MF_K` (inner dimension) |

```
build/release/bench/bench_cpu 8 w=4 b=32 n=1,8
CUDA_VISIBLE_DEVICES=1 build/release/bench/bench_cuda 16 A w=4,6 n=1,64
```

`bench_cuda` and `probe_cuda` exist in a build with CUDA only.

## CUDA diagnostic helpers

`helpers/cuda` reads the compiled CUDA kernels of the library and says what
limits each one: registers, resident CTAs, memory traffic, use of the GPU. Every
tool prints one verdict per kernel, exits 0 if no kernel fails and 1 otherwise.
Run them from the repository root with `python3 helpers/cuda/<tool>.py`. They need
a tree built with `cmake --preset release` (the kernel objects under
`build/release`, and `bench/probe_cuda`), the CUDA toolkit (`cuobjdump`,
`nvdisasm`, `nvcc`; `$CUDA_HOME`, default `/usr/local/cuda`), `ninja`, `c++filt`,
an NVIDIA driver and a GPU that loads `sm_61` code. Python 3 standard library
only. The complete reference is `helpers/USAGE.md`.

| Tool | Question | Needs the probe builds |
|---|---|---|
| `regcheck.py` | does a kernel spill, and do its registers leave room for the wanted CTAs per SM (`--min-ctas`, default 2)? `--plr` names the source lines that hold the registers | no |
| `ctacheck.py` | how many CTAs fit an SM, what limits that, and how does a launch (`--shape M,N,K`) fill the GPU in waves? | no |
| `movementcheck.py` | how many bytes does the kernel request, is that more than its structure needs, and do memory and arithmetic overlap? Flags `REDUNDANT`, `CACHED`, `SERIAL`, `AMP`, `SMALL` | yes |
| `utilcheck.py` | how much of the DRAM and `dp4a` peaks does the kernel reach, and if neither, what bounds it? Flags `IDLE`, `LOW-CTA`, `TAIL`, `CACHED` | yes |

Common options: `--build DIR` (default `build/release`), `--filter REGEX` on the
kernel name (required by `movementcheck.py` and `utilcheck.py`), `--device N`
(default 0) and `--json`.

Kernel names have the form `<op>_<weights>_x_<acts>_<shape>_out_<output>`, for
example `gemv_bsmf4b16_x_mf8a_t5_r2_out_mf16` or
`gemm_bsmf4b16_x_mf16a_tile64x64_out_mf16a`; select with `--filter`, for
instance `--filter 'tile64x64'` or `--filter 'bsmf4b16_x_mf8a'`.

```
python3 helpers/cuda/regcheck.py --filter 'bsmf4b16_x_mf8a_t5' --all --plr
python3 helpers/cuda/ctacheck.py --filter 'tile64x64' --all --shape 14336,512,4096
python3 helpers/cuda/movementcheck.py --filter 'bsmf4b16_x_mf8a_t5_r2' --detail
python3 helpers/cuda/utilcheck.py --filter 'gemv_bsmf4b16_x_mf8a_t5_r2' --detail
```

The usual pass over a kernel is registers, then CTAs, then movement, then
utilization.

The probe builds are variants of the kernels with one cost removed or counted:
`probe-no-memory` (global loads return a hash of the address), `probe-no-compute`
(the kernels load and stage the operands and stop) and `probe-count` (every
operand load adds its bytes and a call to counters). Their results are wrong or
slow and they are never installed. `movementcheck.py` and `utilcheck.py` configure
and build their own probe trees under `build/probe/` on first use, for one format
pair, with the compilers of the release tree, and write the measured DRAM and
`dp4a` ceilings of the GPU to `build/probe/calibration-<GPU name>.json` (delete the
file to measure again). The GPU must be otherwise idle while they run. The presets
`probe-*` build the same variants by hand.

## Static checks and style

```
tools/lint.sh [gcc|tidy|cuda|cppcheck]        # all four without an argument
```

| Check | What it does |
|---|---|
| `gcc` | configures `build/lint` (CPU only, benchmarks on) with `g++-14` and a strict warning set (`-Wconversion`, `-Wsign-conversion`, `-Wold-style-cast`, `-Wshadow`, `-Wnull-dereference` and more), builds from scratch and fails on any warning |
| `tidy` | `clang-tidy-18` over every CPU translation unit of the compile database of `build/lint` (run `gcc` first) |
| `cuda` | configures `build/lint-cuda` with `clang++-18` as the CUDA compiler for sm_61 against the toolkit in `/usr/local/cuda` and the GCC 12 headers, with strict warnings, then `clang-tidy-18` over the CUDA sources |
| `cppcheck` | `cppcheck` over the compile database of `build/lint` (run `gcc` first), with the suppressions of `tools/cppcheck.suppress` |

The exit status is 1 if any check reports anything, 2 for a wrong argument. The
environment variables `PYTHON` (default `python3`) and `JOBS` (default the number
of CPUs) are read. Nothing is suppressed on the command line: the exceptions are
in `.clang-tidy` and beside the code. The script expects the tools and paths
above to exist on the machine.

The code follows the Google C++ style (`docs/styleguide.txt` is a copy of that
guide) at 80 columns, enforced by `.clang-format` and a `.clang-tidy` that enables
every family of checks and turns off only those that contradict a property of the
code (packed byte layouts, intrinsics, fixed lattice constants). Python is
formatted with `black -l 80`, and every source file starts with the SPDX
identifier and the copyright line.
