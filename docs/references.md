# Technical references

Official sources for MF arithmetic, CPU/GPU kernels and their toolchains.
Read the sections relevant to the change before choosing instructions, packing,
synchronization or compiler options. The repository's usage pages describe MF's
actual contracts; external examples do not override its integer-only datapath.

## Fetching and version selection

- Fetch the linked official HTML, PDF or data file and read the relevant text,
  tables and instruction restrictions. A search result, landing page or summary
  alone is not an instruction reference.
- Unversioned links below are stable entry points, not immutable editions.
  Check the document revision and match it to the selected compiler/toolkit,
  CPU ISA or GPU SM. Use official archives for older toolchains; do not infer
  installed-toolchain support from a newer manual or development release notes.
- Intel HTML pages can reject plain HTTP clients with HTTP 403. Try the official
  direct downloads listed below, or follow the download link with a browser.
  JavaScript-based intrinsic guides may require their XML data or offline bundle.
- If a reader cannot extract a large page or PDF, download it outside the source
  tree and inspect the relevant sections with a text/PDF reader. If network access
  is unavailable, use an official offline copy with a known source and revision,
  and report what could not be verified. Never treat an access-denied page as
  documentation or claim to have read a failed fetch.
- Keep this catalog independent of workstation paths and local archives. Do not
  commit downloaded vendor manuals or generated profiling artifacts here.

## MF mathematical foundation

- [MF paper repository][mf-paper]: format definitions, exact products,
  narrow-multiplier factorization, BSMF scale hierarchy, rounding and bounds.
- [Paper LaTeX source][mf-tex] and [raw source][mf-raw]: fetchable equations and
  references to the accompanying tables; read those tables with the derivations.
- [Paper PDF][mf-pdf]: rendered text, equations and tables.
- [MF format contracts](../usage/formats.md): current serialized layouts,
  accepted metadata, lattices, scaling, rounding and determinism.

## CPU architecture and integer SIMD

### Intel x86-64

- [Intel SDM and ISA extensions index][intel-sdm]: architecture, CPUID/OS state,
  instruction semantics, exceptions and new ISA specifications.
  [Combined SDM PDF][intel-sdm-pdf] is the official direct download. Read the
  instruction entries, including signedness, intermediate saturation and
  lane-local behavior of multiply-add, packing and shuffle instructions.
- [Intel Intrinsics Guide][intel-intrinsics]: intrinsic signatures, pseudocode,
  instruction mappings and required features. For machine-readable semantics,
  use [version 3.6.9 XML][intel-intrinsics-xml]; for the complete offline guide,
  use [Intel's offline download][intel-intrinsics-offline]. This XML edition is
  pinned, not an exhaustive reference for newer extensions. An intrinsic may
  expand into multiple instructions; verify the generated assembly.
- [Intel optimization manuals index][intel-opt]: microarchitecture-specific
  execution, cache behavior, dependencies and tuning guidance.
  Direct downloads: [Volume 1][intel-opt-1], [Volume 2][intel-opt-2] and
  [instruction throughput and latency][intel-latency]. Use the table for the
  actual core, not another processor with the same ISA features.
- [AVX10.2 architecture specification PDF][intel-avx10]: extension semantics
  and feature requirements. The [SDM index][intel-sdm] is the discovery point
  for updated specifications. Do not assume AVX10/AVX-512 availability merely
  because the compiler accepts an intrinsic.

### Other CPU targets

These are references for work on the named targets, not claims that MF already
implements an optimized backend for each one.

- [AMD technical documentation portal][amd-docs]: select the AMD64 Architecture
  Programmer's Manual and optimization guide for the actual processor family.
  Intel performance tables are not AMD microarchitecture performance evidence.
- [Arm architecture documentation][arm-arch] and
  [Arm C Language Extensions][arm-acle]: select the target architecture manual
  and the Neon/SVE/SME intrinsic specification. The
  [Neon intrinsic reference][arm-neon] covers Advanced SIMD, including integer
  dot-product and matrix-multiply intrinsics and their architecture requirements.

## NVIDIA GPU and CUDA

For CUDA kernel changes, the PTX ISA is required reading, not an optional
optimization reference. PTX describes a virtual ISA; final SASS and measurements
on the target device are still required to establish the actual datapath.

- [PTX ISA reference][ptx] and [PTX ISA 9.5 PDF][ptx-pdf]: integer arithmetic,
  extended-precision carry/borrow chains, signed/unsigned multiply-high,
  `dp4a`/`dp2a`, bit operations, shifts, conversion and packed representations.
  Read the relevant instruction's semantics, PTX ISA notes and target ISA notes;
  also read the memory consistency model and synchronization/communication
  sections for loads, stores, atomics, fences, barriers, shuffles and async copy.
  The PDF is a pinned edition; use the HTML index's PDF link or the toolkit
  archive for a different version.
- [CUDA Programming Guide][cuda-guide]: execution model, memory spaces,
  alignment, warp participation, independent thread scheduling, synchronization,
  streams, graphs and hardware limits. Follow the relevant chapters from its
  contents; the overview alone does not define these contracts.
- [CUDA C++ Best Practices Guide][cuda-best]: coalescing, shared-memory banks,
  register pressure, occupancy, dependency hiding and timing. Its floating-point
  examples are not permission to introduce floating-point native MF execution.
- [Inline PTX Assembly][cuda-inline]: operand constraints, read/write operands,
  register and label scope, address spaces, `volatile` and memory clobbers.
  Compiler ordering constraints are not a replacement for device memory fences.
- [CUDA Binary Utilities][cuda-binary]: `cuobjdump`, `nvdisasm`, extracting
  PTX/cubins, SASS instruction references, control-flow graphs and register
  liveness (`nvdisasm -plr`). Consult the instruction set for the actual SM.
- [NVCC compiler driver][nvcc]: compilation phases, host compiler support,
  virtual versus real architecture targets, device linking, PTX output and
  `ptxas` resource/spill reports.
- [CUDA Runtime API][cuda-runtime] and [Driver API][cuda-driver]: ownership,
  allocation, streams, events, graph capture and asynchronous error reporting.
  Consult whichever API the changed call chain uses.
- [CUDA toolkit release notes][cuda-release],
  [compatibility guide][cuda-compat] and [toolkit archive][cuda-archive]: match
  toolkit, driver, supported host compiler and architecture requirements.
- [GPU compute capability catalog][cuda-gpus]: identify the device's SM feature
  level; verify actual device properties rather than assuming an ordinal.
- [Nsight Compute documentation][nsight-compute]: kernel metrics, occupancy,
  memory traffic, instruction analysis and profiler overhead.
- [Nsight Systems user guide][nsight-systems]: public-call timelines, launches,
  transfers, synchronization and CPU/GPU overlap.
- [NVIDIA System Management Interface][nvidia-smi]: utilization, clocks,
  temperature, power and throttling when validating measurements.
- [MF CUDA usage](../usage/cuda.md) and
  [diagnostic helpers](../helpers/USAGE.md): repository-specific dispatch,
  workspace/stream rules and profiling procedures. Reading profiler documentation
  does not authorize stopping existing jobs or running Compute Sanitizer.

## Compilers, vectorization and validation

- [Intel oneAPI compiler guide 2026.2][icpx-guide] and
  [direct PDF][icpx-pdf]: options, pragmas, automatic vectorization and runtime
  behavior. [Automatic vectorization chapter][icpx-vector] is also in the PDF.
  For other versions, use [Intel's documentation downloads index][icpx-archive].
- [oneAPI compiler release notes for 2026][icpx-release] and
  [toolkit release notes for 2026][oneapi-release]: version-specific support
  and known issues. These year-specific links are not aliases for future releases.
- [LLVM vectorizers][llvm-vector]: loop/SLP vectorization, reductions, cost
  models, interleaving, tails and optimization remarks.
- [Clang user's manual][clang-manual],
  [language extensions][clang-extensions] and
  [command-line reference][clang-options]: diagnostics, target attributes,
  builtins and loop hints. Check the selected compiler's supported options.
- [Clang development release notes][clang-release],
  [LLVM 23.1.0 release notes][llvm-23] and [LLVM releases index][llvm-releases]:
  distinguish in-progress documentation from a matching released edition.
  Upstream LLVM support alone does not prove support in an Intel compiler build.
- [GCC manuals index][gcc-manuals]: choose the installed release's manual for
  x86 target options, vector extensions, inline-assembly constraints,
  optimization reports and instrumentation.
- [OpenMP specifications][openmp]: SIMD/reduction semantics, data sharing,
  threading and memory ordering; match specification and implementation support.
- [Clang UndefinedBehaviorSanitizer][ubsan] and
  [AddressSanitizer][asan]: integer/shift/overflow checks and memory validation.
  The default undefined-behavior group is not the full integer sanitizer group.
- [MF build guide](../usage/build.md) and
  [testing guide](../usage/testing.md): selected language standards, presets,
  test coverage and strict checks. Do not reconfigure an existing build tree
  with another compiler merely to match a documentation example.

[mf-paper]: https://github.com/srose69/mf-paper
[mf-tex]: https://github.com/srose69/mf-paper/blob/main/mf.tex
[mf-raw]: https://raw.githubusercontent.com/srose69/mf-paper/main/mf.tex
[mf-pdf]: https://raw.githubusercontent.com/srose69/mf-paper/main/mf.pdf
[intel-sdm]: https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html
[intel-sdm-pdf]: https://cdrdv2.intel.com/v1/dl/getContent/671200
[intel-intrinsics]: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
[intel-intrinsics-xml]: https://www.intel.com/content/dam/develop/public/us/en/include/intrinsics-guide/data-3-6-9.xml
[intel-intrinsics-offline]: https://cdrdv2.intel.com/v1/dl/getContent/671338
[intel-opt]: https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
[intel-opt-1]: https://cdrdv2.intel.com/v1/dl/getContent/671488
[intel-opt-2]: https://cdrdv2.intel.com/v1/dl/getContent/787036
[intel-latency]: https://cdrdv2.intel.com/v1/dl/getContent/723498
[intel-avx10]: https://cdrdv2-public.intel.com/836199/361050-intel-avx10.2-spec.pdf
[amd-docs]: https://docs.amd.com/
[arm-arch]: https://developer.arm.com/documentation/architecture
[arm-acle]: https://arm-software.github.io/acle/
[arm-neon]: https://arm-software.github.io/acle/neon_intrinsics/advsimd.html
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
[ptx-pdf]: https://docs.nvidia.com/cuda/pdf/ptx_isa_9.5.pdf
[cuda-guide]: https://docs.nvidia.com/cuda/cuda-programming-guide/index.html
[cuda-best]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
[cuda-inline]: https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html
[cuda-binary]: https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
[nvcc]: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
[cuda-runtime]: https://docs.nvidia.com/cuda/cuda-runtime-api/index.html
[cuda-driver]: https://docs.nvidia.com/cuda/cuda-driver-api/index.html
[cuda-release]: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
[cuda-compat]: https://docs.nvidia.com/deploy/cuda-compatibility/index.html
[cuda-archive]: https://developer.nvidia.com/cuda-toolkit-archive
[cuda-gpus]: https://developer.nvidia.com/cuda-gpus
[nsight-compute]: https://docs.nvidia.com/nsight-compute/
[nsight-systems]: https://docs.nvidia.com/nsight-systems/UserGuide/index.html
[nvidia-smi]: https://docs.nvidia.com/deploy/nvidia-smi/index.html
[icpx-guide]: https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-2/overview.html
[icpx-pdf]: https://cdrdv2.intel.com/v1/dl/getContent/923898
[icpx-vector]: https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-2/automatic-vectorization.html
[icpx-archive]: https://www.intel.com/content/www/us/en/developer/articles/guide/download-documentation-intel-compiler-current-and-previous.html
[icpx-release]: https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html
[oneapi-release]: https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html
[llvm-vector]: https://llvm.org/docs/Vectorizers.html
[clang-manual]: https://clang.llvm.org/docs/UsersManual.html
[clang-extensions]: https://clang.llvm.org/docs/LanguageExtensions.html
[clang-options]: https://clang.llvm.org/docs/ClangCommandLineReference.html
[clang-release]: https://clang.llvm.org/docs/ReleaseNotes.html
[llvm-23]: https://releases.llvm.org/23.1.0/docs/ReleaseNotes.html
[llvm-releases]: https://llvm.org/releases/
[gcc-manuals]: https://gcc.gnu.org/onlinedocs/
[openmp]: https://www.openmp.org/specifications/
[ubsan]: https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html
[asan]: https://clang.llvm.org/docs/AddressSanitizer.html
