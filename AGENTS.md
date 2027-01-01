# Working on MF

MF is a numerical library, not an application framework. Build fast, transparent,
composable primitives so users can assemble inference pipelines without writing
their own arithmetic, packing or device plumbing.

## Start with the actual code

- Reading the [MF paper](https://github.com/srose69/mf-paper) is mandatory for
  numerical work. Read the format definitions, exact-arithmetic derivations,
  narrow-multiplier construction, BSMF scale hierarchy, output rounding and
  accumulator bounds before designing a format or kernel. Follow the equations
  and their tables, not just the abstract or benchmark results. The
  [paper source](https://github.com/srose69/mf-paper/blob/main/mf.tex) and
  [PDF](https://github.com/srose69/mf-paper/blob/main/mf.pdf) are public.
- Before designing or changing CPU/GPU code, read the official architecture,
  ISA and compiler documentation for the target you are actually coding.
  Fetch the relevant pages or official PDF/data downloads from
  [docs/references.md](docs/references.md) when web access is available; read
  the instruction semantics and restrictions, not just search snippets or an
  agent's summary. For CPU work, check lane signedness, saturation, shuffle
  boundaries, feature detection and compiler vectorization rules. For CUDA
  kernel work, reading the NVIDIA PTX ISA reference is mandatory, alongside
  the relevant programming, inline-assembly and binary-utilities sections:
  verify integer widths, carry/borrow, shifts, memory ordering, synchronization
  and the required PTX version/SM. Use documentation matching the selected
  toolchain and device; a current manual does not make a new instruction
  available on an older target. If fetching fails, use an identifiable official
  offline copy and report the limitation; do not claim to have read an
  inaccessible source or guess its contract. Keep the public URL catalog
  usable from a clean checkout, without depending on local reference archives.
- Read [CONTRIBUTING.md](CONTRIBUTING.md), the relevant usage pages below and the
  complete implementation files you will change. Follow the call chain through
  dispatch, kernels, bindings and tests; a grep hit or a previous agent's summary
  is not a code review. Do not claim to have read files you only sampled.
- Inspect the working-tree status and relevant diffs before editing. There may
  be substantial unfinished work from the maintainer or another session. Preserve
  it; do not reset, clean, overwrite or remove unrelated files or build trees.
- Implement the requested work, not just a plan or a list of findings. Think
  through the representation and datapath first, then make focused changes and
  validate them. Ask only when a real ambiguity blocks a consequential decision.
- Follow the issue-coordination rules in [CONTRIBUTING.md](CONTRIBUTING.md): open
  or reuse a tracking issue when taking on contribution work, identify `noarch`
  or the architecture/ISA/device, and name the exact TODO section and bullet.
  Comment on an existing issue rather than creating a duplicate.
- Agents, autoresearch loops and other automation are welcome when they benefit
  the work and follow the same rules. Review delegated changes and keep parallel
  work from conflicting over files, build trees or device resources.
- Do not commit, push, rewrite history, move tags or publish packages unless
  explicitly requested. Authorized commits use the maintainer's configured
  identity, without AI attribution trailers.
- Keep reports short and factual, in Russian when addressing the maintainer.
  Source comments and public documentation are English.

## Repository map

| Area | Responsibility and starting points |
|---|---|
| [include/mf/](include/mf/) | Public C++ API: [gemm.hpp](include/mf/gemm.hpp), [encode.hpp](include/mf/encode.hpp), [ops.hpp](include/mf/ops.hpp), views and output storage. |
| [include/mf/formats/](include/mf/formats/) | BSMF, MFW and MF-A definitions, byte layouts, parsers, scales and element packing. Shared semantics, not backend tuning. |
| [include/mf/core/](include/mf/core/) | Header-only general MF tensors: fixed U/Q lattices, quantizers, exact GEMV/GEMM and CPU/CUDA implementations. Separate from BSMF/MFW product dispatch. |
| [include/mf/mf.h](include/mf/mf.h) | Public C ABI: opaque objects, caller-owned buffers, status codes, flags, devices and streams. |
| [include/mf/cuda.hpp](include/mf/cuda.hpp), [include/mf/cuda/](include/mf/cuda/) | CUDA product API, device ownership, codec, MF-A operations and explicit linear workspace. |
| [kernels/reference/](kernels/reference/) | Scalar integer references, exact products, rounding and deterministic approximations of nonlinear functions. |
| [kernels/cpu/](kernels/cpu/), [kernels/cpu/intel/](kernels/cpu/intel/) | CPU dispatch and optimized format decoders, integer math, GEMM/GEMV drivers and the AVX2 search of the BSMF encoder ([kernels/reference/bsmf_search.hpp](kernels/reference/bsmf_search.hpp) is its scalar reference). |
| [kernels/cuda/formats/](kernels/cuda/formats/), [kernels/cuda/common/](kernels/cuda/common/) | Device operand representations, packing, bounded arithmetic, PTX helpers and synchronization. |
| [kernels/cuda/dp4a/](kernels/cuda/dp4a/) | Integer GEMM/GEMV algorithms, operand staging, accumulation, epilogues and tuning. |
| [kernels/cuda/codec/](kernels/cuda/codec/), [kernels/cuda/math/](kernels/cuda/math/), [kernels/cuda/ops/](kernels/cuda/ops/) | Device conversions, nonlinear arithmetic, elementwise operations and row reductions. |
| [src/encode.cpp](src/encode.cpp), [src/cpu/](src/cpu/) | Encoding and compiled CPU operation entry points. |
| [src/capi.cpp](src/capi.cpp), [src/capi_tensor.cpp](src/capi_tensor.cpp) | C ABI validation and dispatch; general MF tensor storage and products. |
| [src/cuda/](src/cuda/) | Host-side CUDA dispatch, device allocation, codecs, linear workspace and operation launches. |
| [python/mf/](python/mf/) | NumPy-facing package; [_capi.py](python/mf/_capi.py) declares the ctypes ABI, [ops.py](python/mf/ops.py) exposes native math, [torch.py](python/mf/torch.py) owns PyTorch integration. |
| [tests/](tests/) | References, backend tests, ABI/binding tests, installed-package consumers and shared harnesses. Registration is in [tests/CMakeLists.txt](tests/CMakeLists.txt). |
| [bench/](bench/) | Product, core, quantizer and operator benchmarks; [probe_cuda.cu](bench/probe_cuda.cu) supports targeted CUDA diagnosis. |
| [helpers/cuda/](helpers/cuda/) | Registers/liveness, resident CTAs, traffic and utilization diagnostics. See [helpers/USAGE.md](helpers/USAGE.md). |
| [CMakeLists.txt](CMakeLists.txt), [cmake/](cmake/) | Options, object groups, generated instances, package exports and test stamps. Backend instance lists live beside the kernels. |
| [pyproject.toml](pyproject.toml), [.github/workflows/](.github/workflows/) | Wheel configuration and CI. Distribution name is `multifloat`; import name is `mf`. |
| [tools/](tools/) | Strict compiler, clang-tidy and cppcheck validation. |

Generated instance sources and build configuration belong to the build tree.
Change their generators, such as [cmake/mf_build.cmake](cmake/mf_build.cmake) and
the backend instance lists, not generated outputs. Tests link per-format object
groups deliberately; do not replace that with linking the entire library merely
to hide a missing dependency. CPU callers of `mf::Apply` need `mf_cpu_ops`, not
just `mf_host`.

The paper supplies the mathematical scheme, not the current source-file map.
Verify its implementation details against this tree and the usage pages: the
library has evolved beyond the paper's measured kernels. Do not transplant a
paper implementation or its accumulator types without deriving the bounds of
the path being implemented.

## Documentation map

| Document | Consult or update for |
|---|---|
| [srose69/mf-paper](https://github.com/srose69/mf-paper) | Required mathematical foundation: lattices, factorization, scale hierarchy, exact sums, rounding and width bounds. Read the relevant tables with the text. |
| [docs/references.md](docs/references.md) | Official CPU/GPU ISA, CUDA/PTX/SASS, compiler and profiling documentation; stable entry points, direct downloads and version selection. Fetch and read the sections relevant to the target before kernel work. |
| [README.md](README.md) | Public overview, quick starts, supported capabilities and navigation. |
| [usage/formats.md](usage/formats.md) | Lattices, profiles, serialized bytes, scale rules, limits, rounding and determinism. |
| [usage/cpp.md](usage/cpp.md) | C++ headers, views, products, operations, core tensors and CMake consumers. |
| [usage/c-api.md](usage/c-api.md) | C ABI, ownership, buffer strides, flags/status, devices and streams. |
| [usage/cuda.md](usage/cuda.md) | Device representations, kernel paths, synchronization and workspace ownership. |
| [usage/python.md](usage/python.md) | NumPy-facing types, encoding, products, native operations and errors. |
| [usage/torch.md](usage/torch.md) | Tensor subclasses, supported operators, model conversion, gradients, compile/capture limitations. |
| [usage/build.md](usage/build.md) | Toolchains, presets, format restrictions, installed targets and wheels. |
| [usage/testing.md](usage/testing.md), [tests/README.md](tests/README.md) | Test selection, reference coverage, mutations, benchmarks and static checks. |
| [helpers/USAGE.md](helpers/USAGE.md) | CUDA diagnostic arguments, kernel discovery and probe artifacts. |
| [docs/styleguide.txt](docs/styleguide.txt) | Google C++ style; apply the repository-specific rules below. |
| [TODO.md](TODO.md) | Concrete missing implementation work, including codebooks, fused operators and native tensor execution. |
| [NOTICE](NOTICE), [COMMERCIAL.md](COMMERCIAL.md), [LICENSE-EXCEPTIONS](LICENSE-EXCEPTIONS) | Attribution and licensing; do not change grants as part of an unrelated code task. |

Check documentation against implementation in both directions. A feature added to
one layer is not automatically available in every binding or backend. Update the
relevant usage page and executable example when changing a public contract.
Keep roadmap items technical; preserve existing tasks and section structure.
Do not replace them with generic priorities, reporting bureaucracy or repeated
caveats. Only describe working features as implemented.

## Arithmetic and format contracts

- Products use exact integer accumulation and one final output rounding. Preserve
  codes, scale bytes and exact sums across kernels, devices and thread counts for
  the same operands and output scale. See [determinism](usage/formats.md#determinism).
- MF-A add/mul have exact integer semantics. Nonlinear functions use defined,
  deterministic integer approximations: backend agreement and approximation to
  the mathematical function are separate checks. Preserve domain, saturation,
  scale and flag behavior; do not claim exact real-valued nonlinear arithmetic.
- MF-A layer activations are MF8-A or MF16-A, with a scale byte per 32 values.
  Static MF16 output is not a substitute for MF16-A between layers. General core
  MF tensors are a separate API; do not confuse them with the MF-A representation.
- **No floating-point arithmetic inside native execution.** Products, MF
  operations, scaling, reductions and epilogues operate on integers. Do not decode
  to float, use floating-point accumulation or nonlinear functions, then
  re-encode; do not substitute FP4/FP8 arithmetic for the integer datapath.
  Floating-point inputs and stored tensor scales are boundary representations:
  extract integer mantissas and exponents for execution. Explicit encoders and
  casts are separate APIs, not an implicit fallback inside an MF operation.
- Preserve tie-breaking, signed-zero behavior where specified, padding,
  alignment, endianness, reserved bytes and parser bounds. An intentional format
  change needs an explicit contract, encoder/decoder and independent reference.
- Signed values, unsigned magnitudes and raw packed bits are different
  representations. State which one each operand carries. Modular arithmetic,
  masks and carry/borrow words use unsigned types; signed overflow and invalid
  shifts are not implementation techniques. Preserve sign extension across words
  and distinguish signed from unsigned multiply-high and comparison instructions.
- Separate encoder quality from arithmetic correctness. Preserve byte-exact
  encoding tests for unchanged contracts. For deliberately new quantizers or
  codebooks, evaluate the stated objective and end-to-end quality, not equality
  to an older encoder's chosen codes alone. Do not weaken references to hide bugs.

## Derive the minimum-width arithmetic

- Build a range ledger for every stage: decoded lattice integers, factored
  digits/planes, dot lanes, block sums, scale products, shifts, reduction nodes
  and the final rounding input. Derive bounds from the format, accepted metadata
  and reduction length, including tails and worst-case equal-sign operands.
  Cancellation in a final sum does not bound its intermediate sums.
- Use the **smallest proven arithmetic width and register representation** at
  each stage. A 16-bit code does not require a 64-bit accumulator; a wide final
  scale product does not require a wide inner dot loop. Do not choose int64 or
  int128 merely because it is convenient or because the reference uses it.
  Widen at the latest safe boundary, and prove the interval between widenings.
- Exploit the format's numerical structure. For profile U, use the knee and
  even upper nodes to factor `K = z * 2^s` into narrow multiplies and shifts.
  For profile Q, derive factorization and digit bounds from its actual steps;
  do not assume U's parity or width bounds. Consider centered digits, separate
  sign corrections, shared powers of two and bounded plane sums where they
  reduce the datapath without changing a single product.
- Place scales at the cheapest exact granularity. Fold a small scale into an
  operand only when the resulting signed/unsigned lanes fit the multiplier;
  otherwise weight bounded block sums. Defer row/tensor factors to the output
  stage when algebra permits. Never merge planes before a narrow multiply if
  their combined range exceeds its inputs.
- Distinguish logical bit width from machine storage width. On CUDA, carry wide
  exact values in the minimum required 32-bit words with explicit carry/borrow
  and word-wise shuffles. Use native wide operations only where their lowering
  is justified; inspect it. A wider scalar oracle is not a kernel design.
- Bound additions, products and shift counts before casts. C++ promotions can
  turn small unsigned operands into signed `int`; casting an already-overflowed
  expression does not fix it. Account for the extra sign bit, mixed-sign
  multiplication, high-word sign extension and unsigned wrap-around separately.
  Test each range boundary, not only random tensors.

## Code style and lint

- Use [.clang-format](.clang-format): Google style, two-space indentation and
  80 columns. Comments and docstrings also fit 80 columns. Keep the existing
  `.hpp`/`.cpp` and `.cuh`/`.cu` conventions and path-derived include guards.
- C++ types/functions use `PascalCase`, constants and scoped enumerators use
  `kName`, variables use `snake_case`, and private members follow the existing
  trailing-underscore convention. C ABI names stay `mf_*` / `MF_*`; Python APIs
  retain Python naming. Follow neighboring code, not a new naming dialect.
- Include what the file uses. Use rooted project include paths, not `../` paths;
  preserve include grouping and namespaces. Do not add header-level
  `using namespace` directives or rely on accidental transitive includes.
- Make integer widths, conversions and ownership explicit where they matter.
  A cast must match a proven range, not merely silence a diagnostic. Preserve
  const correctness and express inline-assembly effects with correct operands
  and clobbers.
- Comments explain the current algorithm, invariants, bounds and ownership.
  No session narratives, assistant names, historical "old/now/fixed" notes or
  compatibility commentary in code. Avoid comments that just restate syntax.
- Python follows `black -l 80`. Keep Python 3.9 compatibility, as declared in
  [pyproject.toml](pyproject.toml). New source files retain the existing SPDX
  expression and copyright-header convention.
- Edit through reviewed patches/edit tools, not ad-hoc sed/Python/regex rewrites.
  Run formatters only on relevant files; inspect their diff. Do not mass-format
  unrelated work.
- Treat [.clang-tidy](.clang-tidy) and strict warnings as useful checks. Fix the
  code before adding suppressions. Do not disable a warning family, relax flags
  or declare a false positive without evidence. A justified exception is narrow
  and documented. Local test/benchmark configurations also apply.

The copied style guide's generic language-version advice does not override the
build: public headers target C++17, compiled host code defaults to C++23 and CUDA
sources use C++20. Keep public headers usable at their advertised standard.

## Design for the datapath and the caller

- Design like an integer hardware datapath, not a loop over decoded values.
  Before coding, construct the execution/dependency tree from packed loads to
  decoding, multiplies, partial sums, weighting, reduction and rounding. Mark
  widths, fan-out, ownership, reuse and live ranges; identify the critical path
  and independent work that can execute alongside it.
- Map partial products and sums onto a reduction tree. Consider Dadda/Wallace
  compression, carry-save forms and balanced trees where they shorten carry
  propagation; compare them with the target's integer dot/MAC instructions.
  Translate that reasoning into real instructions and lane/register layouts,
  not a literal software gate simulation. Do not serialize all terms through
  one accumulator when independent bounded chains can reduce dependency depth.
- Plan operand packing, tile reuse, staging and synchronization with that tree.
  Prefer a small shared algorithm with format traits to copied kernels. Prove
  warp/CTA ownership and memory ordering; replacing barriers with counters needs
  a correct publication, completion and reuse protocol, not just fewer waits.
- Decode/reconstruct operands at the right granularity and reuse them. Do not
  move unpacking into every consumer's dot loop or allocate a fully decoded weight
  tensor to make a local kernel look faster. Keep packed weights and native
  activations useful across layers.
- **Read generated PTX, then final SASS, rather than guessing.** Inspect the
  affected format/shape instances for multiply widths, carries, conversions,
  division, shifts, repeated decoding, address arithmetic, loads and barriers.
  Check that integer intrinsics and inline assembly produce the intended
  instructions. PTX is a virtual ISA: verify actual instruction selection,
  register allocation and spills in the compiled target too. For CPU paths,
  inspect the generated SIMD instructions and dependency chains.
- Reduce register liveness and spills by restructuring the algorithm, using
  `nvdisasm -plr` evidence. Remove unnecessary live values, shorten temporary
  lifetimes and reuse operand reconstruction. Do not loosen launch bounds to
  conceal spills or maximize occupancy as an end in itself. Respect deliberate
  persistent-CTA designs; measure useful work and latency as well as resident CTAs.
- Validate large shapes and byte ranges at the host boundary; partition safely
  before using bounded 32-bit device indices. Splitting independent outputs is
  not the same as splitting a reduction; preserve exact partial-sum aggregation.
- A rewrite replaces the obsolete path. Update callers and tests and remove dead
  kernels, instance registrations, helper discovery and documentation in the same
  change. No compatibility shims or parallel legacy variants unless requested.
  Genuine algorithms for different shapes/ISAs are not obsolete merely because
  there is more than one dispatch choice.
- Expose native operations through the appropriate C++, CUDA, C and Python /
  PyTorch layers. Follow existing operation dispatch rather than making users
  stitch together reference kernels, manual reshapes or conversions.
- C ABI changes require matching ctypes field order, widths, enum values and
  signatures. Validate shapes, strides, devices and optional pointers; keep
  errors actionable and ownership explicit. Test from a real C consumer.
- CUDA calls use the caller's stream. Preserve buffer/workspace lifetime across
  asynchronous work and give concurrent streams independent scratch. Prepare
  allocations and lazy planes before graph capture. Cached linear workspace is
  not graph-safe merely because it was warmed up; use caller-owned workspace.
- Preserve PyTorch leading dimensions, current stream, storage ownership and
  documented gradients. Do not claim `torch.compile` or CUDA Graph support from
  eager success or tensor flatten/unflatten hooks alone.
- Separate host-known specialization constants from device-selected scales.
  Prepare and validate fixed metadata before execution; device-resident metadata
  still needs bounded arithmetic and a defined error/status boundary. Do not
  remove checks or synchronize every layer merely to simplify dispatch.
- Fusion must state its rounding boundaries. Preserving a composed operator and
  rounding only the final fused result are different contracts, not interchangeable
  optimizations.

## Build, test and measure

Use the configured CMake build/test integration when available and obey its tool
restrictions. Portable CLI procedures are documented in
[usage/build.md](usage/build.md) and [usage/testing.md](usage/testing.md).

- The presets in [CMakePresets.json](CMakePresets.json) are the source of truth:
  `cpu` is CPU-only, `release` uses CUDA if detected, `san` is CPU ASan/UBSan,
  and `mutate-*` / `probe-*` are deliberately altered validation builds.
  `icpx` selects Intel oneAPI for CPU work and has a configure preset only;
  do not invent matching build/test presets. Keep GCC/Clang compatibility.
- CUDA requires a working toolkit and compatible host compiler. Check the
  selected cache and compiler before reconfiguring; do not switch compilers in
  an existing build tree. `MF_NATIVE=ON` is machine-specific; distributable
  builds use `MF_NATIVE=OFF`.
- `MF_WEIGHTS` restricts BSMF only. `none` retains every MFW width/profile and
  header-only core formats. `MF_ACTS` restricts BSMF/MFW activation kernels.
  Cache format names and consumer C++ type macros are different interfaces.
- Installed `mf::shared` / `mf::core` discovery does not require static OpenMP
  or CUDA dependencies. Pure-C shared consumers must not enable CXX. Preserve
  these contracts when changing package exports or link dependencies.
- Reuse the configured Python environment. Ensure tests load the intended
  library through `MF_LIBRARY` and the intended source package through
  `PYTHONPATH`; an unrelated installed wheel is not validation of local edits.
- Run the affected tests first, then broaden coverage as the change requires.
  Numerical tests require all formats; a restricted build omits that suite.
  `install_smoke` and [t_restricted.py](tests/python/t_restricted.py) validate
  restricted packages, not the whole numerical matrix.
- Cover format boundaries, tails, long reductions, saturation, scales, layouts,
  invalid input and relevant devices/thread counts. Use independent integer
  references, not an optimized kernel as its own oracle. Keep stamped `check`
  dependencies current when adding source or tests.
- Apply the relevant strict checks from [tools/lint.sh](tools/lint.sh), plus
  formatting. For new bit arithmetic, include Clang integer/shift/undefined
  sanitizer validation where supported; the normal `san` preset is not an
  integer-sanitizer run. Do not run Compute Sanitizer unless requested.
- Mutation tests must catch their injected fault; their expected-failure status
  is intentional. Mutation/probe libraries must never be installed or released.
- Do not stop existing expensive runs without authorization. Avoid concurrent
  GPU benchmarks/tests or competing heavy jobs. Background execution, when the
  environment permits it, needs an actual process/terminal ID and a checked exit
  status. Do not claim a cancelled, skipped or merely launched run passed.
- For CUDA measurements, inspect utilization, clocks and throttling first.
  Interleave baseline/candidate measurements on the same device and input.
  Record the actual device and ISA; do not assume an ordinal or compare runs
  under different thermal/load conditions. Keep examples device-neutral.
- Measure both kernel and public-call costs: preparation, lookups, conversions,
  scratch, allocation, launch count and synchronization. Separate setup from
  steady-state timing. Use [bench/](bench/) and CUDA diagnostics rather than
  guessing a bottleneck from source alone.
- New quantization formats, including vector codebooks, must preserve or improve
  inference performance at comparable effective bit rate and quality. Co-design
  encoding, packed layout and native products; account for codebook metadata and
  lookup traffic. Better reconstruction error is not permission to regress decode
  or prefill. See [Formats](TODO.md#formats).

Before finishing, inspect the final diff, check whitespace and documentation
links, and report what changed, which checks actually ran and any unresolved
failures. Distinguish inherited findings from regressions introduced by the patch.

These instructions are public and must work from a clean checkout. Do not add
private transcripts, local memory paths or workstation-specific scratch data.
Run table/data generators in a scratch copy and bring back only reviewed outputs;
do not overwrite published paper results as a side effect of library development.
