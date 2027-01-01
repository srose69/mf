# Changelog

## 3.1.0

- Native MF-A nonlinear functions, softmax, RMSNorm and fused SwiGLU through
  C++, CUDA, C and Python/PyTorch, with deterministic integer approximations.
- AVX2 SiLU/SwiGLU and CUDA integer function chains with independent references.
- Reworked BSMF CUDA GEMM staging over packed activation codes, centered int16
  lanes with dp2a and format-derived accumulator bounds.
- Lazy activation planes, stream/device workspace caches, explicit cache trim
  and caller-owned CUDA linear workspace for graph capture.
- PyTorch leading-dimension operations and versioned serialized host weights;
  changing output scales retains native weight handles.
- Zero PyTorch output scale padding for deterministic serialized CUDA results.
- BSMF encoder: a float32 search on AVX2 with bounds that skip the codes that
  cannot win, a start from the range that wins on the weights of language
  models, and the range of a large tensor chosen on a sample of its rows. The
  header, tensor scale and steps are unchanged. The code of the scale of each
  row is chosen by the error, within two steps of the reference's rule. The fit
  of the steps of profile Q runs on the same search, its candidates in
  parallel. The bytes are the same on every CPU and thread count.
- Python: `mf.Tensor`, the general MF tensors (MF4/6/8/16, profiles U and Q,
  tensor exponent, optional block multipliers) with quantization, values and
  requantization, and `F.linear(acts, tensor)` in `mf.torch` for their product
  with MF-A activations.
- Examples: a forward pass of a Llama-architecture model on MF-A activations
  (`examples/forward.py`), its comparison with float and with the quants of
  llama.cpp (`examples/compare.py`), the speed of the products in the formats
  given (`examples/bench.py`) and quantization-aware training with float master
  weights (`examples/train.py`).
- Separate installed shared/core and static dependencies, restricted-package
  consumers, expanded diagnostics, documentation and issue templates.

## 3.0.1

- PyTorch: normalize row slices, including negative bounds and empty results;
  invalidate cached weights on buffer replacement and handle inference tensors;
  preserve shared linear layers during conversion.
- Sequence the relative-code read before its shift, and use fixed C++ enum
  underlying types at the C API boundary so invalid C arguments can be checked.
- Reject reserved activation scale bits, unrepresentable BSMF tensor scales and
  Python integer arguments that would be truncated by ctypes.
- Require a complete, unique code dump in the independent decoder crosscheck.
- Cap CUDA weight pieces at the GEMM grid.y limit.
- Run PyTorch tests in CI and preload the runtime for Python tests under ASan.
- Include LICENSE-EXCEPTIONS with the packaged license files.
- Link the GCC C++ runtime into Linux wheels so they load on older systems.

## 3.0.0

License

- The library is released under the GNU AGPLv3 (`AGPL-3.0-only`) or a commercial
  license (`LicenseRef-MF-Commercial`, [COMMERCIAL.md](COMMERCIAL.md)). The
  versions up to 2.0.0 stay under Apache-2.0 with the LLVM exception.

The library is restructured around one format description, one kernel tree per
architecture and one build. The API of 2.x is replaced; there are no wrappers
for it.

Formats and tensors

- BSMF has a byte format with two layouts of the elements, `kLane` (CUDA) and
  `kDword` (CPU), and a profile byte. Profile Q (a step table in the header) is
  read by every kernel on the CPU and on CUDA.
- MF weights without blocks (MFW): MF4, MF6, MF8 and MF16 in profile U and Q
  with one exponent per tensor, with their own kernels on the CPU (AVX2) and on
  CUDA.
- Activations are MF8-A and MF16-A only. The static activation path is gone.
- The C interface has the general MF tensors (`mf_tensor_*`): quantizers,
  conversions, the product of two tensors on the CPU or a CUDA device, and
  `mf_tensor_linear`, the product of MF-A activations and a weight tensor.

Kernels

- CPU: `kernels/cpu/intel` (formats, math, GEMM driver), AVX2 chosen at run
  time; MF16-A inputs; profile Q.
- CUDA: `kernels/cuda` (formats, dp4a GEMM tile and GEMV kernels, codec,
  operations), one 64 x 64 tile with two CTAs per SM where the kernel needs
  more than 128 registers; the codec and the operations on MF-A tensors in
  device memory; the host code is built as C++20.
- Operations on MF-A tensors: `add` and `mul`, rounded once into MF16-A, on the
  CPU and on the device; the MF16x2-A pair on the CPU.

Interfaces and build

- The C API (`mf/mf.h`, libmf) and the Python package `mf` (distribution name
  `multifloat`) with the PyTorch integration `mf.torch`; CMake `find_package(mf)`
  with presets, per-instance objects and `MF_WEIGHTS`, `MF_ACTS` to restrict the
  formats (`MF_WEIGHTS=none` for MFW only).
- The host code is built as C++23; the public headers need C++17.
- Documentation in `usage/`; static checks in `tools/lint.sh`; diagnostic
  helpers for the CUDA kernels in `helpers/cuda`.
