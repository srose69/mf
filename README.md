# MultiFloat (MF) and BSMF

Number formats for low-precision inference, and exact integer kernels for them.

**Paper:** [*MultiFloat: Piecewise-Uniform Number Formats for Low-Precision Inference*](paper/mf.pdf) (source in [`paper/`](paper/); Zenodo: [doi:10.5281/zenodo.25727245](https://doi.org/10.5281/zenodo.25727245))

<p align="center"><img src="assets/fig_grids.png" width="640" alt="Where the nodes of MF, floating-point and posit formats lie"></p>

## Overview

- **MF** (MultiFloat) is a family of 4-, 6-, 8- and 16-bit formats. A code is a position on an integer grid: the grid is cut into equal ranges, each range has a constant step, and every value is an integer times one power of two. A dot product is therefore an exact integer sum that is rounded once, at the end, and gives the same result on every device, thread count and kernel. Profile U needs no table (`K = m + max(0, m - m0)`), profile Q stores one step per range in a tensor header.
- **BSMF** is the block-scaled variation of MF, for weights: MF codes with a two-level integer scale, an 8-bit row scale and a 4-bit relative code per block of 8 to 32 values, whose range (0.75 to 4 octaves) the encoder chooses per tensor.
- **MF8-A / MF16-A** are MF with one scale byte per block of 32 values, for activations and outputs. A static scale is the special case of equal bytes.
- **Code in this repository:** a header-only reference library of MF itself (formats, conversion, one-rounding arithmetic, exact GEMV/GEMM), and exact CPU (AVX-VNNI) and CUDA (`dp4a`) kernels for BSMF weights with MF8 activations and MF16 outputs, bit-identical to scalar integer references.

## Results

One decoder layer of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (24 layers, hidden size 1024, layer 11), mean over its seven projection matrices:

| weights | bits/weight | SQNR (dB) | MSE relative to BSMF4 |
|---|---|---|---|
| **BSMF4, blocks of 8** | 4.50 | 23.4 | 1× |
| llama.cpp Q4_K | 4.50 | 22.6 | 1.2× |
| NVFP4 | 4.50 | 20.5 | 1.9× |
| **BSMF4, blocks of 16** | 4.25 | 21.9 | 1× |
| MXFP4 | 4.25 | 18.6 | 2.1× |

At 6 and 8 bits BSMF is 3.7 and 16.2 dB above MXFP6 and MXFP8.

<p align="center"><img src="assets/fig_pareto.png" width="640" alt="SQNR and MSE of BSMF, MX and NVFP4 against the stored bits per weight"></p>

For activations, MF8-A (8.25 bits per value) is 1.9 dB better than llama.cpp's `Q8_1` when channels have outliers and 0.3 dB worse when they do not, and a static scale fails on outliers. MF16-A is 38 dB above BF16 on the same activations. The SwiGLU chain of one layer, with inputs derived from the tensors of the layer, shows where the error grows:

<p align="center"><img src="assets/fig_swiglu.png" width="640" alt="SQNR along the SwiGLU chain"></p>

Method, all tables and the limits of the study are in the paper.

## Quick start

Requirements: g++ with C++17 and OpenMP (AVX-VNNI is used if the CPU has it), Python 3 with NumPy. The CUDA targets need nvcc and a compatible host compiler (the Makefile uses `-ccbin g++-12 -arch=sm_61`; edit `NVFLAGS` for your GPU). `requirements.txt` lists everything the paper scripts need (PyTorch with CUDA for the searches and the BSMF quantizer).

```
python3 examples/quickstart.py
```

quantizes a random matrix to BSMF4, the activations to MF8-A, runs the exact kernel with an MF16-A output and decodes it:

```
weights 4.509 bits/weight, activations 8.266 bits/value, output scale bytes 11 distinct
SQNR of the output Y = X W^T: 22.6 dB
```

The kernels are header-only: `bsmf/cpu/bsmf.hpp` (`parse`, `parse_act`, `gemm_exact`, `gemm_mf16`, `gemm_mf16a`) and `bsmf/cuda/bsmf.cuh`; `tests/bsmf_capi.cpp` is a small C API for Python (`ctypes`). The byte layout of a BSMF tensor is in section 5.5 of the paper, the output layout of MF16-A in section 5.4.

## Kernel performance

Exact arithmetic, MF8-A activations, MF16-A outputs, `M = 14336`, `K = 4096`.

| | GPU, Tesla P4: GB/s at N=1 | GPU: Top/s at N=512 | CPU, i5-14600KF: GB/s at N=1 | CPU: Top/s at N=512 |
|---|---|---|---|---|
| BSMF4, block 8 | 130 | 1.5 | 83 | 0.78 |
| BSMF4, block 16 | 124 | 2.1 | 74 | 0.79 |
| BSMF4, block 32 | 129 | 2.3 | 74 | 0.79 |
| BSMF6, block 16 | 132 | 2.0 | 67 | 0.79 |
| BSMF6, block 32 | 134 | 2.2 | 68 | 0.81 |
| BSMF8, block 16 | | | 56 | 0.48 |
| BSMF8, block 32 | | | 58 | 0.59 |

**These are reference kernels, not tuned or specialized ones.** Their job is to show that the formats can be computed exactly and efficiently with plain integer arithmetic, and to serve as bit-exact references for other implementations. They are written for exactness and portability first and are not tuned per architecture:

- Measured on one Pascal GPU (Tesla P4, compute capability 6.1) and one desktop CPU, because those are the devices available. The GPU kernels use `dp4a`; there is no tensor-core, FP8 or FP4 path, no autotuning, no architecture-specific scheduling, and no multi-GPU support.
- They are blocked and vectorized (128-bit loads, register tiling, double buffering, a recursive-halving warp reduction in the GEMV kernels), but they are not compared with vendor-tuned libraries (cuBLAS, CUTLASS, llama.cpp kernels), and nothing here claims to match them.
- Only `M = 14336`, `K = 4096` was benchmarked. The numbers are not an upper bound of the formats: on devices with integer or low-precision matrix units the same arithmetic should run faster, by an amount that depends on the implementation.
- At N=1 the GPU kernels read the weights at 88 % of the measured read bandwidth of the P4 (148 GB/s), so at small N they are limited by memory, as expected. Timings drift by up to about 8 % between sessions; only comparisons made within one session are reliable (the paper gives the cost of the dynamic output scale).

## Repository layout

```
bsmf/           BSMF (block-scaled MF) kernels: cpu/bsmf.hpp, cuda/ (instances, kernels, host interface), mf16.hpp (output rounding, host and device)
mf.hpp quant.hpp gemm.* gemv.*   MF library: the formats MF{4,6,8,16}-{Q,U}, conversion and rounding, exact GEMV/GEMM with one MF16-U scale code per block
tests/          tests and benchmarks (C++, CUDA, Python)
examples/       quickstart.py
paper/          the paper, its generated figures and tables, the scripts and data behind them
assets/         figures of this README
Makefile        build and test targets
```

## Tests

```
make -j test                      # MF library: 7 test programs
make -j test-bsmf                 # BSMF CPU kernels against the scalar reference, Python integers and the MF library
make crosscheck                   # independent Python decoder over every code of every MF format
make test-san                     # both CPU libraries under AddressSanitizer and UBSan
make mutate-bsmf MUT=A_GT         # a mutated scale rule in the device code: t_bsmf_cuda must fail (A_GT, A_MU, D16)
make -j tests/t_bsmf_cuda && CUDA_VISIBLE_DEVICES=0 ./tests/t_bsmf_cuda   # BSMF CUDA kernels
make -j tests/t_cuda && CUDA_VISIBLE_DEVICES=0 ./tests/t_cuda             # CUDA tests of the MF library
```

All tests report `0 failures`; the case counts are listed in the paper (sections 6 and 8). The CUDA targets need CUDA 12.x (CUDA 13 no longer builds sm_61). The CUDA kernels are built one instance per object under `bsmf/build/` (about 15 s on 20 cores); `make BSMF_DIR=<dir>` builds them elsewhere. Benchmarks: `make tests/bench_bsmf tests/bench_bsmf_cuda`, then `./tests/bench_bsmf a A` (`a`: MF8-A activations) and `./tests/bench_bsmf_cuda A` (always MF8-A activations); `A` selects the MF16-A output, without it the output scale is static.

## Reproducing the paper

See [`paper/README.md`](paper/README.md): build the PDF, build the arXiv package, regenerate every table and figure. The evaluation uses [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) at revision `2fc06364715b967f1860aea9cf38778875588b17` (24 layers, hidden size 1024; the single file `model.safetensors-00001-of-00001.safetensors`, 1.7 GB, SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`). It is not part of this repository; the scripts take its path as an argument:

```
hf download Qwen/Qwen3.5-0.8B model.safetensors-00001-of-00001.safetensors --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir model
```

## Known limitations

- The inputs of the SwiGLU study are synthetic and structured (parameters in `hard_acts` in `paper/scripts/swiglu_one.py`); there are no recorded activations and no end-to-end inference.
- Quality is measured as reconstruction error of weights and of layer outputs of one decoder layer; no perplexity or task scores.
- Nothing was run on FP8, FP4 or integer matrix units. The paper shows that the integer values of MF are exact in FP16, in E4M3 (or as the sum of two E4M3 values) and, for MF4, in E2M1 (except 5 = 4 + 1), so the same sums map onto those units; this is an argument, not a measurement.
- The CUDA kernels cover BSMF4 and BSMF6 (BSMF8 is CPU only).

## Citation

```bibtex
@misc{mf2026,
  title        = {{MultiFloat}: Piecewise-Uniform Number Formats for Low-Precision Inference},
  author       = {Ivan K.},
  year         = {2026},
  howpublished = {\url{https://github.com/srose69/mf}},
  doi          = {10.5281/zenodo.25727245},
  note         = {Preprint, Zenodo}
}
```

## License

The code (`bsmf/`, `mf.hpp`, `quant.hpp`, `gemm.*`, `gemv.*`, `tests/`, `examples/`, `paper/scripts/`, the Makefile) is under the [Apache License 2.0](LICENSE). The text, figures and tables of the paper (`paper/mf.tex`, `paper/figs/`, `paper/tables/`, `paper/mf.pdf`) are under [CC BY 4.0](paper/LICENSE). Every source file carries an SPDX identifier.

`paper/scripts/ggml_quants.py` reimplements the Q4_K and Q8_K quantizers of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License) from its algorithms; see [`NOTICE`](NOTICE).
