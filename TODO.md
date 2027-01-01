# To do

**Building the fastest, transparent and composable primitives to make a
state-of-the-art inference engine easy to write—without hand-coding the whole
pipeline.**

Remaining work on kernels, formats and native tensor execution. Products keep
exact accumulation and one output rounding
([usage/formats.md](usage/formats.md#determinism)).

## CUDA

- **GEMV kernels for profile Q and for MF weights without blocks.** BSMF weights
  of profile U already have a small-batch path. Profile Q and
  [MFW](usage/formats.md#mf-weights-without-blocks-mfw) use GEMM tiles even for
  1 to 8 tokens. Add dedicated kernels that reuse each weight row across those
  tokens instead of launching an under-filled tile; support both activation
  widths and MF16 / MF16-A outputs.
- **Quantizers and conversions of `mf_tensor` on a device.** `mf_tensor_from_values`,
  `mf_tensor_to_values` and `mf_tensor_requantize` run on the CPU. Add device
  counterparts for the general MF formats, including block multipliers and
  quantizer flags. A tensor created or changed on the GPU should remain there,
  as MF-A activations already do through `mf/cuda/codec.hpp`.
- **Planes of the product for the next layer.** The product of two tensors
  (`mf_tensor_gemm_acts`) writes the exact sums to a buffer of the stream and
  rounds them to MF16-A in a second kernel, and the next product splits the codes
  into `int8` planes again. Let the output stage write planes and scale bytes
  directly, with packed codes when the consumer needs them. Carry that
  representation through consecutive layers to remove repeated splitting.
- **MF16-A in the epilogue of the core GEMM.** Round each group of 32 output
  features inside the GEMM kernel, where its exact sums already reside. This
  removes the full-size sum buffer and the separate rounding launch. Keep the
  exact-output path for callers that request the sums.
- **Registers and CTAs.** Reduce register pressure and spills in the MF16-A
  BSMF4/6 tiles with blocks of 32, MFW tiles and BSMF8 GEMV kernels. Adjust tile
  shapes, live accumulator ranges and staging. The persistent
  `GemvCtaMf16a` runs one CTA per SM by design; optimize its useful work and
  latency separately from the occupancy of ordinary GEMM tiles. The
  [CUDA helpers](usage/testing.md#cuda-diagnostic-helpers) locate these costs.
- **Bytes loaded.** The GEMM tile loads the activations again for each weight-row
  tile. Improve activation reuse and weight decoding through tile shape,
  staging and scheduling; reduce redundant loads and intermediate writes rather
  than increasing scratch to hold another fully decoded tensor.

## Sizes

- **Rows longer than 2^20 (`cols` above 1 048 576).** Split the reduction into
  column ranges aligned to 32 and to the weight block. Return exact sums from
  each range, combine them in 128 bits, then choose MF16-A scale bytes and round
  once. Add a CUDA column offset for the strided packed layouts; the CPU driver
  already has a column range. Extend the encoder/parser limits after establishing
  partial-sum bounds for every weight and activation width. The existing
  partitioning of large buffers splits independent outputs, so it cannot replace
  this reduction over column ranges.
- **Tuning of the AVX2 kernels.** BSMF4/6 fold the relative scale into int16
  weights; BSMF8 weights sub-block sums. Compare folded operands with later
  weighting, reduce repeated unpacking across activation panels, and tune GEMV
  and GEMM microkernel shapes and widening intervals. Add runtime AVX-VNNI
  dispatch so portable builds can use it; it currently depends on `MF_NATIVE`.
  Retain the AVX2/FMA baseline. AVX-512, AVX10 and AMX are further backends.
- **MF tensors with blocks.** Add vectorized CPU products and a packed CUDA
  linear path that apply the block multipliers to exact segment sums.
  `mf_tensor_linear` with blocked weights is CPU-only; the generic CUDA core
  GEMM already handles blocks that are multiples of 32. Reuse its arithmetic
  while removing decoded-element loops from the specialized path.

## Other architectures

The library has kernels for x86-64 with AVX2 and for NVIDIA devices of compute
capability 6.1 and newer. Add backends under `kernels/`, using the same separation
of formats, arithmetic and algorithms as `kernels/cpu/intel` and `kernels/cuda`.
Each backend shares the format semantics and exact-output reference.

| Target | The integer path it would use |
|---|---|
| ARM CPUs (Apple silicon, Neoverse, Cortex) | the int8 dot product of ARMv8.2 (`SDOT`), the int8 matrix multiply of `I8MM`, SVE and SME |
| x86-64, newer instructions | AVX-VNNI and AVX-512 VNNI, AMX int8 tiles, AVX10; a run-time dispatch to them |
| NVIDIA tensor cores | the int8 matrix instructions of Turing and newer, as a second algorithm directory next to `dp4a/` |
| AMD GPUs (ROCm, HIP) | the packed int8 dot product of the GCN and RDNA instruction sets |
| AMD Ryzen AI (XDNA) and Ryzen CPUs | the NPU through its vendor toolchain; the Zen cores through the x86-64 items above |
| Intel GPUs and NPUs (Xe, Arc) | the `dp4a` and `DPAS` instructions through SYCL or Level Zero |
| Apple GPU (Metal) | Metal compute kernels over the integer arithmetic of the GPU |
| Qualcomm, MediaTek, Samsung and other mobile NPUs | their integer engines through the vendor runtime, if it exposes the int8 dot product |
| Proprietary integer engines, TPU-like and RISC-V accelerators | the int8 multiply-accumulate array of the device; the vector extensions of RISC-V for a CPU |
| FPGA and ASIC | a description of the datapath (int8 multiplies, int32 sums, one rounding) as RTL or HLS, with the reference as its test bench |

- **NVIDIA tensor cores.** Add an integer matrix backend alongside `dp4a/` for
  prefill and larger batches. Map signed lattice planes to int8 operands,
  accumulate bounded segments in int32, and widen before applying block/row
  scales. Keep the existing exact epilogue and a dp4a path for small batches and
  older devices. This requires its own operand packing, tile layout and dispatch;
  replacing a dot instruction alone does not use the matrix units effectively.

What a port needs from the format is already fixed: the layouts of the elements
(`kLane` for a thread that owns a row, `kDword` for a vector of rows), the
planes of 7 bits for lattice integers above 127, and the bounds on the 32-bit
partial sums ([usage/formats.md](usage/formats.md)). A target without an int8 dot
product computes the same sums with widening multiplies; it is slower, not
different.

## Platforms and packaging

- **Operating systems.** The build is tested on Linux only. Windows and macOS
  need supported compiler configurations, 128-bit integer support, shared-library
  loading and install-package tests. The presets currently name `g++-14`.
- **CPU-only wheels and a conda package.** Publish CPU-only binaries for systems
  that do not need CUDA, alongside the CUDA-enabled Linux x86-64 wheel on PyPI.
  CPU-only wheel builds already exist in CI; add release packaging and dependency
  handling for the additional distributions.
- **Machines without AVX2.** Exercise the portable BSMF/MFW scalar path and
  resolve the AVX2 requirement of the C API's core MF tensor operations, so a
  baseline x86-64 wheel has consistent behavior across its public interfaces.

## Formats

- **Quantization algorithms and fitted codebooks.** Improve the joint choice of
  element nodes, tensor/row/block scales and profile-Q steps, rather than fitting
  each in isolation. Add calibration-aware objectives for layer outputs and
  outliers, with deterministic search and bounded integer lattices. Keep fitting
  and expensive search in encoding; the inference kernel consumes the prepared
  representation without an optimizer or float reconstruction in the dot loop.
- **Vector codebooks and structured quantization formats.** Develop codebooks
  for short groups of weights, including product, additive and lattice-structured
  variants. Co-design vector dimension, index packing, scale granularity and
  codebook storage with the CPU/CUDA kernel. Prefer small integer codewords,
  shuffle-friendly tables and reusable tile staging; avoid a dependent global
  lookup for each multiply or a full-size decoded weight buffer. Define the
  serialized layout, integer reconstruction and accumulation bounds, then add
  the encoder, independent reference and native product kernels together.
- **No inference performance regression.** New quantizers and codebook formats
  must preserve or improve GEMV/GEMM latency and throughput on their target
  backends, not trade speed for a lower reconstruction error. Compare decode and
  prefill at matched effective bits per weight and end-to-end quality, including
  codebooks, scales, padding, lookup traffic, staging, scratch and public-call
  overhead. Seek faster kernels as well as better quantization; a candidate that
  loses performance stays experimental rather than replacing the fast path.
- **MF16x2-A.** Add CUDA kernels and a C interface for the pair of MF16-A tensors
  used for higher precision. The host reference and its tests already exist in
  `kernels/reference/pair.hpp`.
- **Operations in MF.** Add subtraction, row broadcasts and bias on MF-A tensors,
  and expose products of activation tensors for attention. Feature-axis
  transpose/repacking and reductions are needed to connect those products to
  softmax and the next projection without float conversions. Add/mul, division,
  powers, activations, softmax and RMSNorm already exist on CPU and CUDA; extend
  their interfaces to general MF tensors as those types become available.

## Fused transformer operations

- **Scaled dot-product attention (SDPA).** Add a native equivalent of
  `torch.nn.functional.scaled_dot_product_attention`: scaled `Q K^T`, masking,
  softmax and the product with `V`. Support batched heads, different query/key
  lengths, MHA, GQA and MQA, causal and boolean/additive masks, and an explicit
  attention scale. Keep masks separate from finite MF codes and define fully
  masked rows. Start with a composed integer reference and an inference path
  with `dropout_p=0`, with explicit scales and rounding at each stage.
- **Tiled fused attention.** Compute attention in query/key tiles with online
  softmax and value accumulation, avoiding the full score and probability
  matrices. Define integer rescaling of the running maximum, normalization and
  weighted sum, so tile size and reduction order preserve the operator's result.
  Add separate prefill and single-token decode paths; retain a composed path
  for shapes or masks the fused kernel does not handle.
- **QKV, RoPE and KV-cache.** Fuse compatible Q/K/V projections, bias and head
  packing; implement RoPE and optional Q/K normalization on native tensors.
  Append rotated keys and values directly to a device-resident KV-cache, keeping
  its format and scales with the data. Support position offsets and grouped heads
  without copying the whole cache or repeating K/V for each query head.
- **Norm and residual epilogues.** Fuse residual addition with RMSNorm/LayerNorm,
  and projection output with bias and residual addition. Reuse row reductions and
  write the next layer's codes, scale bytes and planes directly. Preserve the
  rounding boundaries of the operation chain; define separately any variant
  that rounds only the final fused result.
- **Fused feed-forward blocks.** Combine gate/up projections, SwiGLU or GELU,
  and activation packing; connect the result to the down projection and residual
  epilogue. Existing SwiGLU removes the intermediate SiLU tensor; extend that
  reuse to projection outputs and scale selection to eliminate additional
  launches and full-size temporary tensors.
- **Framework integration.** Expose the fused operations through C/C++ and
  registered PyTorch operators, with tensor metadata and explicit workspace for
  compiled execution and CUDA Graphs. Extend SDPA with dropout and backward using
  defined RNG, scale and gradient semantics; preserve the existing inference path.

## Interfaces

- **MF/MFW tensors in Python and PyTorch.** Add types for MF4/6/8/16 in profiles
  U/Q, with tensor exponents and optional block multipliers. Expose the existing
  MFW and general `mf_tensor` products, conversions and serialization. Keep
  packed data, scales and device storage owned by tensors; changing execution
  device should reuse the encoded weights rather than quantize them again.
  Python currently exposes only BSMF `Weights` and MF-A `Acts`.
- **A device-resident layer path.** Connect those tensors to linear, norms,
  activations and residual operations through common tensor views. Reuse packed
  weights and activation planes, and keep outputs on the device between layers.
  Add output-buffer variants where needed to avoid per-call allocation. The
  general core product currently returns host storage unless called through its
  MF16-A device-output interface.
- **`torch.compile`.** Replace traced `ctypes` calls with registered PyTorch
  operators over codes and scale tensors. Add FakeTensor/Meta implementations
  for shape propagation, and make the existing tensor flatten/unflatten hooks
  handle symbolic leading dimensions. Compile a fixed-scale linear/activation
  chain with `fullgraph=True`, preserving native output bytes and the existing
  float-input `Linear` gradient. This removes Python dispatch from repeated
  inference and lets MF operators participate in compiled models.
- **CUDA Graphs.** Expose C++ `LinearWorkspaceBytes` and caller-owned
  `LinearWorkspace` through the C API and PyTorch path. Prepare weight payloads,
  planes, outputs and scratch before capture; retain them through replay and
  give concurrent streams separate scratch. Capture a fixed-scale chain of
  projection, norm, activation and residual operations. The current Python
  linear path uses cached workspace that rejects capture; explicit storage
  removes that obstacle and amortizes launches for small-batch inference.
- **Model-specialized execution.** Apply the dynamik principle[^dynamik]: prepare
  only the kernel instances a model needs, with stable dimensions, formats and
  fixed `kx`/`ko` as template constants. Validate their assumptions during
  preparation and guard calls against changed metadata; cache compiled instances
  by source, dependencies, target architecture, compiler and flags. Keep a generic
  path for genuinely dynamic parameters and compile/resolve instances before
  graph capture, not on every input or replay. Specialization must preserve the
  generic path's arithmetic and errors, not just remove runtime checks.
- **Scales without host readback.** Fixed `kx`/`ko` already avoid scale readbacks.
  Add device-resident automatic scale selection and consumption so dynamic
  inputs can remain in the tensor path without synchronizing each layer with
  Python. Store scale state with execution tensors and make it usable by both
  compiled operators and graph replay. Keep synchronous validation for host-known
  exponents. For device-selected scales, check the same bounds on the device,
  including the value-exponent gap of `mf_add` (`kMaxAddExponentGap`), and record
  errors in per-execution status storage. Define an explicit status/readback
  boundary rather than copying scales to the host between every pair of layers.

## Unit benchmarks

- **Independently tunable targets.** Add component benchmarks under `bench/`,
  alongside the end-to-end GEMM/GEMV programs. Build and run one component or
  format family without running the rest. Select shapes, widths, profiles,
  layouts, CPU ISA and CUDA kernel/tile variants from arguments, so competing
  implementations can be compared on the same input.
- **Kernel building blocks.** Benchmark unpacking, codebook lookup, vector and
  plane reconstruction, int8/int16 dot microkernels, block-scale weighting,
  widening, exact epilogues, MF16-A scale selection, casts, quantization and
  relayout separately. Reuse prepared operands and scratch to isolate the
  component being tuned; check its
  output against the reference outside the timed region.
- **Math and fused operators.** Add isolated cases for exp/log, reciprocal and
  roots, SiLU/GELU/SwiGLU, row softmax, RMSNorm/LayerNorm, RoPE and SDPA. For fused
  paths, run the corresponding composed chain on the same tensors to expose
  savings in launches, intermediate traffic and scratch. Cover short/long rows,
  tails, prefill, decode and grouped heads.
- **Timing boundaries.** Separate direct kernel time from the public-call path,
  including dispatch, allocation and automatic scales. Use CUDA events on the
  execution stream and controlled CPU repetitions; keep setup, validation and
  transfers outside kernel-only timing. Include repeated-call and graph-replay
  variants to distinguish arithmetic tuning from launch overhead.

## Tests

- **Quantizers and codebook formats.** Check deterministic fitting and encoding,
  serialization, index bounds and malformed tables. Compare reconstructed integer
  vectors and their products with an independent reference; cover tails, scale
  extremes and every supported layout. Check the quantization objective and
  layer-output quality on fixed inputs, including codebook and scale metadata in
  storage comparisons. Use the unit/product benchmarks for the performance gate.
- **MFW mutation builds.** Add faults in plane reconstruction, widening and
  output scaling, and verify that the MFW tests catch them. Existing mutations
  cover BSMF kernels and the MF16-A scale rule
  ([mutation builds](usage/testing.md#mutation-builds)).
- **Static and integer-sanitizer checks.** Integrate `tools/lint.sh` and a
  compiler configuration with `-fsanitize=integer` into the automated checks to
  catch indexing, shifts and narrowing errors outside the address/undefined
  sanitizer coverage.
- **Tensor, compiled and graph execution.** Extend the existing reference tests
  to the new tensor types and operator paths. Cover layout/format changes,
  checkpoint restoration, replay with changed input, scratch lifetime and
  concurrent streams. Run the new interfaces against installed packages and
  restricted-format libraries, including `MF_WEIGHTS=none`.
- **Fused transformer arithmetic.** Compare fused outputs with the defined
  integer reference, and decoded results with PyTorch SDPA and transformer
  operations for approximation/quantization error. Cover causal and cross
  attention, fully masked rows, GQA/MQA, RoPE offsets, KV-cache growth and
  extreme logits. Check that tiling, streams and graph replay preserve results.

[^dynamik]: [dynamik in v0id-img](https://github.com/srose69/v0id-img/tree/main/dynamik)
    generates a model's kernel instances with stable parameters as template
    constants, checks calls against those constants, and caches compiled libraries
    by generated source, primitive sources and compiler flags. Reuse this
    preparation and dispatch principle for MF's native kernels and scale metadata.
