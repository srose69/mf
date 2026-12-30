# To do

What the library does not do yet, and what is planned. Nothing here changes
a result: every operation that exists is exact and gives the same bits on every
device, kernel and thread count ([usage/formats.md](usage/formats.md#determinism)).

## CUDA

- **GEMV kernels for profile Q and for MF weights without blocks.** BSMF weights
  of profile U have kernels that read a weight row once for a few tokens. Profile
  Q and the MF weights ([MFW](usage/formats.md#mf-weights-without-blocks-mfw))
  run on the 64 x 64 GEMM tile at every number of activation rows, which is
  under-filled for 1 to 8 tokens. The result is the same; the speed at a small
  batch is lower than it could be. Measured on a GTX 1080 (`bench_cuda`, M =
  14336, K = 4096, MF8-A activations, MF16-A output): MF4 weights without blocks
  take 1.52 ms at 1 or 8 tokens against 0.24 and 0.38 ms for BSMF4 with blocks
  of 16 (read: 19 GB/s of the weights against 132 GB/s; peak 320 GB/s); with
  MF16-A activations 2.77 ms against 0.19 ms. At 512 tokens the tile is on
  par or faster (10.8 ms against 11.9 ms, 30.1 against 31.8 ms with MF16-A). MF8
  weights: 2.31 ms against 0.97 ms at 1 token.
- **Quantizers and conversions of `mf_tensor` on a device.** `mf_tensor_from_values`,
  `mf_tensor_to_values` and `mf_tensor_requantize` run on the CPU. A tensor is made
  on the host and copied to the device by its first product. Activations are
  encoded on the device by the codec of `mf/cuda/codec.hpp`, so this matters only
  where an MF tensor is made or changed on the device itself.
- **Planes of the product for the next layer.** The product of two tensors
  (`mf_tensor_gemm_acts`) writes the exact sums to a buffer of the stream and
  rounds them to MF16-A in a second kernel, and the next product splits the codes
  into `int8` planes again. The kernel can write the planes and the scale bytes of
  the next product directly and produce the MF16-A codes only for a result that
  goes to the host.
- **MF16-A in the epilogue of the core GEMM.** The same product without the
  buffer of exact sums, by rounding a block of 32 outputs inside the GEMM kernel.
- **Registers and CTAs.** `helpers/cuda/regcheck.py` (two CTAs per SM wanted)
  reports 152 of the 608 kernels of a release build. 139 are the persistent
  MF16-A GEMV kernels (`GemvCtaMf16a`, 512 threads, 79 to 128 registers), which
  run one CTA per SM by design. 14 spill, 8 to 48 bytes of stack: the 64 x 64
  tile of BSMF4 and BSMF6 with blocks of 32 against MF16-A, and of MF4, MF4-Q and
  MF6 weights against MF16-A, and two GEMV kernels of BSMF8 with blocks of 8. The
  helpers list them ([usage/testing.md](usage/testing.md)).
- **Bytes loaded.** `movementcheck.py` reports the bytes each kernel requests
  against what its structure needs; the GEMM tile reads the activations again for
  every row tile. The tool does not fail a kernel for it by default.

## Sizes

- **Rows longer than 2^20 (`cols` above 1 048 576).** The limit comes from the
  64-bit sums inside the kernels: an element adds less than 2^42, so a row of
  2^20 stays below 2^62. A longer row can be taken in pieces of at most 2^20
  columns (a multiple of 32 and of the block) whose exact sums are added in 128
  bits before the one rounding, as the pieces of 4 GB are taken today. It is
  not only a counter: the pieces of a row are not independent outputs, so a piece
  returns its exact sums and the rounding to MF16 or MF16-A (the scale byte of a
  block of 32 outputs depends on the whole sum) is done once after the last one;
  the chunks of 32 columns of a weight tensor are strided in both layouts, so the
  CUDA kernels need a column offset (the CPU driver already has a column range);
  the byte formats, the encoders and the parsers accept `cols` up to 2^20 only.

- **Tuning of the AVX2 kernels.** The kernels are correct and bit-identical to
  the reference. The weighting by the relative code is not applied lazily, as
  late as possible instead of to partial sums: BSMF4 and BSMF6 fold it into
  16-bit weights, BSMF8 weights the sums of sub-blocks. The instructions of
  AVX-VNNI are used only where the compiler is allowed to emit them
  (`MF_NATIVE`), and there is no run-time dispatch to them; AVX-512 and AVX10 are
  not used.
- **MF tensors with blocks** run in a portable integer loop over the decoded
  lattice integers. Only tensors without blocks have the integer kernels, on the
  CPU and on CUDA.

## Other architectures

The library has kernels for x86-64 with AVX2 and for NVIDIA devices of compute
capability 6.1 and newer. Every other target runs the scalar reference, which is
correct and slow. A new target adds a directory under `kernels/` with the layout
of `kernels/cuda` and `kernels/cpu/intel` (the formats, the arithmetic, the
algorithm, what is shared) and must give the same bits as the reference: the
tests that compare against it apply unchanged. Nothing below is started.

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

What a port needs from the format is already fixed: the layouts of the elements
(`kLane` for a thread that owns a row, `kDword` for a vector of rows), the
planes of 7 bits for lattice integers above 127, and the bounds on the 32-bit
partial sums ([usage/formats.md](usage/formats.md)). A target without an int8 dot
product computes the same sums with widening multiplies; it is slower, not
different.

## Platforms and packaging

- **Operating systems.** The build is tested on Linux only. Windows and macOS
  need the 128-bit integer type and the CUDA host compiler to be checked, and the
  presets name `g++-14`.
- **Prebuilt wheels** (`manylinux`, with and without CUDA) and a conda package.
- **A release check on a machine without AVX2**, to see the scalar path run the
  whole suite.

## Formats

- **MF16x2-A**, a number as a pair of MF16-A tensors for a higher precision, has a
  scalar reference on the host (`kernels/reference/pair.hpp`) and a test; it has
  no CUDA kernel and no C interface.
- **Operations in MF.** `add` and `mul` of MF-A tensors exist, on the host and
  on the device. Subtraction, division, a row broadcast, the nonlinear functions
  (exp, SiLU, softmax, RMSNorm) as chains of exact operations, the product of two
  activation tensors (attention) and a bias in MF are not done.

## Interfaces

- **Python and PyTorch** have BSMF weights and MF-A activations. The MF weights
  without blocks and the general `mf_tensor` have no Python type.

## Tests

- **Mutation builds** cover the BSMF kernels and the MF16-A scale rule. The
  kernels of the MF weights without blocks have no mutation that their tests are
  checked against ([usage/testing.md](usage/testing.md#mutation-builds)).
- **The static checks** (`tools/lint.sh`) and the sanitizer build with
  `-fsanitize=integer` are not a ctest test.
