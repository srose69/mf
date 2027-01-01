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
- **BSMF encoder on a device.** `Weights.from_float` and `EncodeBsmf` run on
  the host, including for weights that live on a CUDA device, so they are
  copied to the host and the bytes back. The search of the encoder is float32
  on row-normalized weights with bounds that skip codes
  ([kernels/reference/bsmf_search.hpp](kernels/reference/bsmf_search.hpp)), a
  warp per block. Move it to the device for a tensor that is created or updated
  on the GPU, as quantization-aware training does at every step. The scale of
  the row and of the tensor are exact double values and the host keeps them;
  the device must give the bytes of the host (the same operations in the same
  order as the scalar kernels) and a range `q` chosen from the errors summed
  over the tensor in a fixed order.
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
- **Automatic `kx` for wide-range activations.** The automatic exponent of
  `EncodeMf8a`, `EncodeMf16a`, `mf_acts_find_exponent` and CUDA `FindExponent`
  puts the smallest nonzero block at scale byte 0, so a tensor whose block
  maxima span more than about `2^16` saturates its largest blocks: a block of
  `2^-20` beside a block of ones decodes the ones as 0.083 (MF8-A) or 0.086
  (MF16-A). Take the larger of the current exponent and the smallest one at
  which the largest block clips nothing, derived exactly from the top scale
  (`mu = 15`, `x = 15`) for both widths. Tensors within the range keep their
  bytes; wider ones underflow their smallest blocks onto the byte-0 grid, as an
  explicit `kx` already does. Change the host encoders, `AutoKx`, the CUDA
  block-scale pass and the independent Python reference together, test spans
  on both sides of the boundary on CPU and CUDA, and update the format pages.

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

- **MF/MFW tensors in Python and PyTorch.** `mf.Tensor` exposes the MF4/6/8/16
  tensors of profiles U/Q with tensor exponents and optional block multipliers
  (quantization, values, requantization) and `F.linear` takes one as the weight
  of MF-A activations. Still to do: the serialization of the tensors and of MFW
  (pickle, `state_dict`, files), the product of two tensors and the general
  operations in Python, a PyTorch tensor subclass like `mf.torch.Weights` with
  `Linear`, `convert` and model conversion, and changing the execution device
  without quantizing again. Keep packed data, scales and device storage owned
  by tensors.
- **A device-resident layer path.** Connect those tensors to linear, norms,
  activations and residual operations through common tensor views. Reuse packed
  weights and activation planes, and keep outputs on the device between layers.
  Add output-buffer variants where needed to avoid per-call allocation. The
  general core product currently returns host storage unless called through its
  MF16-A device-output interface.
- **Native PyTorch integration.** Make MF tensors and operations part of the
  PyTorch dispatcher, not Python wrappers around `ctypes`. A model should be
  able to keep packed MF weights and MF-A activations through linear, norms,
  activations and residual operations in eager and compiled execution, with
  floating-point conversion only at explicit boundaries.
  - **Compiled binding and operator schemas.** Add a C++ PyTorch extension with
    `TORCH_LIBRARY` schemas and `TORCH_LIBRARY_IMPL` CPU/CUDA implementations
    calling the existing MF entry points. Register linear products, add/mul,
    division, powers, nonlinear functions, softmax, RMSNorm and SwiGLU; expose
    casts and packing as separate operators. Take ordinary code and scale
    tensors plus validated shape, format and exponent metadata. Return owned
    tensor storage; add explicit out/workspace variants for allocation-free
    execution. Describe mutation and aliasing in the schemas. Neither the
    registered kernels nor repeated model calls should need `ctypes`, NumPy,
    Python object handles or decoded floating-point weight copies.
  - **Tensor representation and ownership.** Connect `Acts`, BSMF weights and
    the planned MF/MFW tensor types to those storage-level operators. Preserve
    logical shapes, leading dimensions, packed strides, format metadata and
    scales through views, selection, concatenation and device moves. Retain
    packed weights and prepared device payloads across calls; invalidate them
    on storage or metadata changes. Make serialization, `state_dict`, buffer
    replacement and device selection work without re-encoding unchanged
    weights or embedding process-local pointers in checkpoints.
  - **Standard torch and module dispatch.** Route supported ATen operations,
    `F.linear`, activations, softmax and RMSNorm to the registered MF operators,
    and make `mf.ops` use the same path for PyTorch tensors. Provide native
    modules and model conversion for projections, norms and feed-forward
    blocks, not only replacements of `nn.Linear` that cast back to float.
    Connect bias, broadcasts, attention and other missing operations as their
    integer kernels are added. Preserve the defined rounding boundaries of
    composed and fused paths. Unsupported shapes or operations must fail
    explicitly rather than silently decode, run a float operator and re-encode.
  - **Compiler-visible metadata.** Add FakeTensor/Meta implementations for
    output shape, dtype, device, strides and aliasing without accessing data or
    allocating real device storage. Support symbolic leading dimensions in
    schemas and tensor flatten/unflatten hooks; guard fixed feature dimensions
    and format assumptions. Keep native operators as callable graph nodes
    rather than decomposing their arithmetic into floating-point ATen code.
    Fixed scales are the first compiled path; automatic scale state belongs
    in device tensors, not data-dependent Python integers or `.item()` calls.
  - **Streams, scratch and gradients.** Allocate outputs through PyTorch and
    use the current stream of each operand's device with correct device guards.
    Preserve storage and prepared payload lifetime across asynchronous work,
    stream changes and graph replay. Expose caller-owned scratch and device
    scale/status storage through the operators; registration alone does not
    make the existing caches capture-safe. Keep native MF-A execution
    inference-only unless an explicit gradient contract is added; register and
    preserve the existing float-input `Linear` gradient separately.
  - **Packaging and execution checks.** Keep PyTorch optional for the C/C++ and
    NumPy package; define how the extension is built and loaded for supported
    PyTorch/toolkit versions. Test schemas with `torch.library.opcheck`, compare
    eager and compiled native bytes against independent references, and cover
    CPU/CUDA dispatch, symbolic batches, checkpoint restoration, changed
    storage, concurrent streams and graph replay. Exercise installed and
    restricted-format packages, not only an in-tree extension.
- **`torch.compile` and export.** Use the registered operators and tensor
  representation in complete native linear/norm/activation/residual chains.
  Run `torch.compile(fullgraph=True)` with Inductor and `torch.export`, with
  symbolic batch dimensions and repeated calls with changed input. Preserve
  native output bytes and the float-input `Linear` gradient, without graph
  breaks at Python dispatch, metadata extraction or native calls. Exported
  graphs must retain operator schemas and serializable tensor state; loading
  them requires the extension, not the original Python handles. Check eager,
  compiled and exported execution separately from CUDA Graph capture.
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
