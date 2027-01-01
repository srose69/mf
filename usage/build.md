# Build and install

MF builds with CMake into three targets: `mf::mf` (static `libmf.a`),
`mf::shared` (`libmf.so`) and `mf::core` (the header-only core library). The same
build produces the tests and the benchmarks ([testing.md](testing.md)), the
install package for `find_package(mf)`, and, through `pip`, the Python package
([python.md](python.md), [torch.md](torch.md)). The interfaces are described in
[c-api.md](c-api.md), [cpp.md](cpp.md) and [cuda.md](cuda.md).

## Requirements

| Item | Requirement |
|---|---|
| CMake | 3.24 or newer |
| Generator | Ninja for the presets; any generator for a plain `cmake -S . -B build` |
| C++ compiler | one that accepts C++23 and has 128-bit integers: GCC 13 or newer (the presets and CI use `g++-14`), Clang 18, Intel icpx 2026.3 |
| CUDA (optional) | CUDA Toolkit 12.0 or newer and nvcc with a host compiler it accepts. The CUDA sources are built as C++20. The reference build uses CUDA 12.0 with `g++-12` as host compiler |
| OpenMP (optional) | found automatically; used by the CPU kernels and the decoders |
| Python 3 with NumPy (optional) | only for the Python tests and the package |
| PyTorch (optional) | only for `mf.torch` and its test |

The public headers need C++17 only; the library and its tests are built with the
standard in `MF_CXX_STANDARD` (default 23). The Intel kernels are written for x86-64
with AVX2; on another architecture the build has the scalar kernels only.

nvcc rejects host compilers newer than it supports. Select one with the
environment variable `CUDAHOSTCXX` (or `-DCMAKE_CUDA_HOST_COMPILER=`), and the
CUDA compiler with `CUDACXX` (or `-DCMAKE_CUDA_COMPILER=`), at the first
configure.

## Quick start

```
cmake --preset release
cmake --build --preset release
ctest --preset release
cmake --install build/release --prefix /opt/mf
```

`--preset cpu` is the same without CUDA. The build directory of a preset is
`build/<preset name>`.

## Presets

`CMakePresets.json` defines these configure presets. All inherit a hidden base:
generator Ninja, `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_COMPILER=g++-14`,
binary directory `build/<preset name>`. Override the compiler on the command line,
for example `cmake --preset release -DCMAKE_CXX_COMPILER=g++-13`.

| Preset | What it configures | Build preset | Test preset |
|---|---|---|---|
| `release` | CPU and, if a CUDA compiler works, CUDA | yes | yes |
| `cpu` | `MF_CUDA=OFF` | yes | yes |
| `icpx` | `MF_CUDA=OFF` with the Intel compilers `icpx` and `icx` from `/opt/intel/oneapi/compiler/latest/bin`; the Intel runtime libraries are linked statically, so the programs run without the oneAPI environment | no (use `cmake --build build/icpx`) | no |
| `debug` | `CMAKE_BUILD_TYPE=Debug` | yes | no |
| `san` | `MF_CUDA=OFF`, `MF_BUILD_BENCH=OFF`, `MF_SANITIZE=address,undefined`, `RelWithDebInfo` with `-O1 -g` | yes | yes |
| `mutate-a-gt`, `mutate-a-mu`, `mutate-d16`, `mutate-hold` | `MF_CUDA=ON`, `MF_BUILD_BENCH=OFF`, and `MF_MUTATE` set to `A_GT`, `A_MU`, `D16`, `HOLD` | yes | yes |
| `probe-no-memory`, `probe-count`, `probe-no-compute` | `MF_CUDA=ON`, tests off, benchmarks on, install off, and `MF_PROBE` set to `NO_MEMORY`, `COUNT`, `NO_COMPUTE` | yes | no |

The mutation presets and the probe presets are for development; what they do is
described in [testing.md](testing.md).

## CMake options

All variables are cache variables, set with `-D<name>=<value>`.

| Variable | Default | Meaning |
|---|---|---|
| `MF_WEIGHTS` | `all` | the BSMF formats with kernels: `all`, `none` (no BSMF kernels: a build of the MF weights without blocks only), or a list such as `bsmf4_b16;bsmf8_b32`. A name is `bsmf<W>_b<B>` with `W` in 4, 6, 8 and `B` in 8, 16, 32. The kernels of the MF weights without blocks are built for every width in every case |
| `MF_ACTS` | `all` | the activation formats with kernels: `all`, or `mf8a` and / or `mf16a` |
| `MF_CUDA` | `AUTO` | the CUDA kernels: `AUTO` builds them if a CUDA compiler works, `ON` fails the configure if none does, `OFF` builds none |
| `MF_NATIVE` | `ON` | compile for the CPU of the build machine (`-march=native`). With `OFF` an x86-64 build uses `-mavx2 -mfma` as its baseline |
| `MF_BUILD_TESTS` | `ON` at top level, `OFF` in a subproject | build the tests |
| `MF_BUILD_BENCH` | `ON` at top level, `OFF` in a subproject | build the benchmarks |
| `MF_INSTALL` | `ON` at top level, `OFF` in a subproject | the install rules and the `find_package(mf)` package |
| `MF_CXX_STANDARD` | `23` | the C++ standard of the host code of the library, tests and benchmarks |
| `MF_SANITIZE` | empty | sanitizers for the library and the tests, as the value of `-fsanitize=`, for example `address,undefined` (with `-fno-sanitize-recover=undefined`) |
| `MF_MUTATE` | empty | a deliberate fault for a test build: `A_GT`, `A_MU`, `D16`, `HOLD`; needs CUDA |
| `MF_PROBE` | empty | a probe build of the CUDA kernels without one cost: `NO_MEMORY`, `NO_COMPUTE`, `COUNT` |
| `CMAKE_BUILD_TYPE` | `Release` | set to `Release` when neither a build type nor a multi-config generator is given |
| `CMAKE_CUDA_ARCHITECTURES` | `61` when undefined | the CUDA targets; see below |

Other variables that affect the build and are not options of MF:
`CMAKE_CUDA_COMPILER`, `CMAKE_CUDA_HOST_COMPILER`, `CMAKE_CXX_COMPILER`,
`Python3_EXECUTABLE` (the interpreter for the tests; the tests that need
Python are left out, with a message, if it has no NumPy), and
`CMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` to build without OpenMP.

`MF_NATIVE=ON` applies to the library, the tests and the benchmarks, not to a
program that links the library. A binary distribution of the library uses
`MF_NATIVE=OFF`.

The configure step prints one line with the result: the version, the weight
formats, the activation formats, whether the Intel kernels are built, and the CUDA
architectures. The Intel kernels are built when the compiler flags define AVX2.

### Restricting the formats

Every pair of a weight format and an activation format is a separate kernel, so
the build time and the size of the library grow with the number of formats. A
program that needs few of them configures the list:

```
cmake -S . -B build/small -G Ninja -DMF_CUDA=OFF \
      -DMF_WEIGHTS="bsmf4_b16;bsmf8_b32" -DMF_ACTS=mf8a
cmake --build build/small
```

A call that needs a format that is not built fails with `mf::NotBuiltError` in C++
and `MF_ERROR_NOT_BUILT` in C. `MF_WEIGHTS` restricts BSMF only: `none` removes
all BSMF kernels, not the MFW kernels (MF4, MF6, MF8 and MF16, both profiles).
`MF_ACTS` restricts the activation formats for both BSMF and MFW products.
The header-only `mf::core` formats are not restricted by either option.
See the [format availability matrix](cpp.md#format-availability).

When the build has exactly one BSMF weight format, the
targets `mf::mf` and `mf::shared` define `MF_WEIGHTS` for their consumers, and
`MF_ACTS` likewise for one activation format; then a program holds that one
BSMF dispatch choice when both are selected (see [cpp.md](cpp.md)); this does
not remove MFW kernels or the C interface from the shared library. These are C++
type-name macros (`MF_WEIGHTS=Bsmf4B16`, `MF_ACTS=Mf16a`), not the CMake cache
values (`MF_WEIGHTS=bsmf4_b16`, `MF_ACTS=mf16a`). CMake does not pass the cache
values as compiler definitions; `CMAKE_ARGS` in a pip build sets the cache only.
Neither target definition is attached to `mf::core` or used to compile libmf
itself. Do not put CMake format names in `CXXFLAGS` as macro values.
The numerical tests need every format; with a restricted build they are not
defined and the configure says so. The install smoke test also runs in restricted
builds when `MF_INSTALL=ON`, without sanitizers or mutations.

### The CUDA architecture

`CMAKE_CUDA_ARCHITECTURES` defaults to `61`: machine code for sm_61 and the PTX
of compute_61. Devices of a newer architecture run the PTX through the driver.
Add architectures to get machine code for them:

```
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES="61;75;86"
```

The kernels need compute capability 6.1 or newer (`dp4a`); an older device is not
usable at any setting.

## The generated build configuration

The configure step writes `<build>/include/mf/build_config.hpp`, installed with
the headers. `mf/config.hpp` reads it.

| Macro | Value |
|---|---|
| `MF_BUILT_WEIGHTS(X)` | an X-list `X(width, block)` of the BSMF formats with kernels; empty for `MF_WEIGHTS=none`. It does not list MFW widths |
| `MF_BUILT_MF8A`, `MF_BUILT_MF16A` | 1 if the kernels for that activation format are built |
| `MF_BUILT_INTEL` | 1 if the AVX2 kernels are built; otherwise the CPU calls run the scalar reference |
| `MF_BUILT_CUDA` | 1 if the CUDA kernels are built |

The kernel instances themselves are generated into `<build>/instances`, one source
file per format pair, and are rewritten only when their content changes.

## Runtime CPU dispatch

The AVX2 kernels are used for BSMF weights and for MF weights without blocks
(widths 4, 6, 8 and 16) in layout `kDword`, of profile U or Q, with
`cols % 32 == 0`, when the processor reports AVX2 and FMA at run time. The
kernels of the MF weights are built for every width, whatever `MF_WEIGHTS`
restricts (`MF_ACTS` restricts their activation formats). Otherwise
the scalar kernel runs; both give the same bits. A build with `MF_NATIVE=OFF`
compiles the Intel kernels for AVX2 and FMA only, so the library, and a wheel,
run on any x86-64 processor: one with AVX2 and FMA uses the Intel kernels, any
other the scalar kernel. A native build may use more instructions (AVX-VNNI where the
compiler has it) and is for the machine that built it; the run-time check does not
cover them. Do not distribute a native build to other CPUs, even within x86-64;
use `MF_NATIVE=OFF` for portable binaries. `OMP_NUM_THREADS` sets the number of
threads of the CPU kernels.

On the CUDA side the device is chosen per call (`mf_options.cuda_device` in C,
`cudaSetDevice` in C++); `CUDA_VISIBLE_DEVICES` restricts which devices exist.

## Install and `find_package`

```
cmake --install build/release --prefix /opt/mf
```

installs (under the `GNUInstallDirs` locations) the headers of `include/mf`, the
generated `mf/build_config.hpp`, `libmf.a`, `libmf.so` with its version links
(soname `libmf.so.3`), and the CMake package `mf` (`mfConfig.cmake`, the targets
file and a version file that accepts the same major version). The headers in
`kernels/` are not installed. The install rules exist when `MF_INSTALL` is on.

```cmake
cmake_minimum_required(VERSION 3.24)
project(app LANGUAGES CXX)
find_package(mf 3.0 REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE mf::mf)        # or mf::shared, mf::core
```

```
cmake -S . -B build -DCMAKE_PREFIX_PATH=/opt/mf
```

The static target requires `CXX` in the consuming project and finds OpenMP and
the CUDA toolkit when the archive was built with them. `find_package(mf)` loads
this target by default when `CXX` is enabled. Otherwise it loads the shared
and header-only targets. To use only the shared target, choose `COMPONENTS shared`:

```cmake
project(app LANGUAGES C)
find_package(mf REQUIRED COMPONENTS shared)
add_executable(app main.c)
target_link_libraries(app PRIVATE mf::shared)
```

A CUDA build of the shared library needs its CUDA runtime at run time. The
consuming C project does not need to find the CUDA toolkit at configure time.
`COMPONENTS shared` does not search for OpenMP or the CUDA toolkit, even in a
C++ project. `COMPONENTS core` likewise loads only the shared and header-only
targets; `COMPONENTS static` explicitly requests the static target and fails
if the project has not enabled `CXX`. The install smoke test checks these cases
with dependency discovery disabled for shared and core consumers.
A project in the same tree can use `add_subdirectory` or `FetchContent` instead:
the three targets are defined and the tests, benchmarks and install rules are off.

## Python package

The package `multifloat` (import name `mf`) builds libmf with scikit-build-core
and places `libmf.so` beside the Python files.

```
pip install multifloat           # the wheel from PyPI (Linux x86-64, CPU and CUDA kernels)
pip install .                    # from a checkout: CPU kernels, and CUDA kernels if nvcc is found
pip install ".[torch]"           # with mf.torch
pip install ".[test]"            # with pytest
```

The wheel on PyPI is built in the `manylinux_2_28` image with GCC 14 and CUDA
12.0 and repaired with `auditwheel` (it carries its own `libgomp` and statically
linked GCC C++ runtime), so it runs
on Linux distributions with glibc 2.26 or newer for the published 3.1.0 wheel
(tagged `manylinux_2_26_x86_64.manylinux_2_28_x86_64`). The build image version
is not necessarily the minimum glibc version in the repaired wheel's tag.
The sdist builds the package
on the machine that installs it. Prebuilt wheels are provided for Linux x86-64,
not macOS or Windows; on those platforms pip needs a source build and a suitable
toolchain (in particular, C++23 and 128-bit integers), not just Python.

Runtime requirements: Python 3.9 or newer and NumPy 1.22 or newer (installed by
pip). A source build also needs CMake
3.24 or newer and a C++ compiler (pip installs `scikit-build-core` and, if
needed, CMake in its build environment). The build is configured by the
environment:

| Variable | Effect |
|---|---|
| `CXX` | the C++ compiler (the presets are not used by pip) |
| `CUDACXX` | the CUDA compiler (nvcc); without a working one the wheel has no CUDA |
| `CUDAHOSTCXX` | the host compiler of nvcc |
| `CMAKE_ARGS` | extra CMake cache `-D` options, for example `-DMF_CUDA=OFF`, `-DCMAKE_CUDA_ARCHITECTURES="61;86"`, `-DMF_WEIGHTS=bsmf4_b16` (not the C++ type name) |

scikit-build-core appends `CMAKE_ARGS` after the definitions in
`pyproject.toml`, so an explicit MF `-D` there overrides a package default.
For example, `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` disables OpenMP in a
source wheel too. The backend manages `CMAKE_BUILD_TYPE` and
`CMAKE_INSTALL_PREFIX` itself; they are not supported `CMAKE_ARGS` overrides.
For a debug wheel use pip's `--config-settings=cmake.build-type=Debug` instead.
`Python3_EXECUTABLE` selects the numerical-test interpreter
only if `MF_BUILD_TESTS=ON`; it does not choose the Python interpreter running
pip or change the wheel's Python tag. Check the configure output when overriding
defaults; the pip build does not use the CMake presets.

By default the wheel is configured with `MF_NATIVE=OFF` (AVX2 and FMA baseline,
checked at run time), no tests, no benchmarks and no install package. A CUDA wheel links the
static CUDA runtime, so it needs the NVIDIA driver but no toolkit on the machine
that runs it. A CPU-only wheel, as built in the project's CI:

```
CXX=g++-14 CMAKE_ARGS="-DMF_CUDA=OFF" python -m pip install .
```

The package finds libmf in this order: the file named by the environment variable
`MF_LIBRARY`, the package directory, the build trees `build/*/libmf.so` of a
source checkout.

## Targets of the build

| Target | Content |
|---|---|
| `mf` | static library `libmf.a`, alias `mf::mf` |
| `mf_shared` | `libmf.so`, alias `mf::shared` |
| `mf_core` | header-only interface target, alias `mf::core` |
| `check` | with tests on: runs the tests whose inputs changed since their last success ([testing.md](testing.md)) |
| test and benchmark programs | `build/<preset>/tests/` and `build/<preset>/bench/` |
