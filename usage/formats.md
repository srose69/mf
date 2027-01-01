# Formats and tensors

This page describes the number formats of MF as a user of the library sees them: what a value is, what the tensors contain, where rounding happens, how a tensor is stored, and which shapes are accepted. The definitions and the proofs are in the paper, [*MultiFloat: Piecewise-Uniform Number Formats for Low-Precision Inference*](https://doi.org/10.5281/zenodo.25727245).

Related pages: [python.md](python.md) (the package `mf`), [torch.md](torch.md) (`mf.torch`), [c-api.md](c-api.md), [cpp.md](cpp.md), [cuda.md](cuda.md), [build.md](build.md).

## Idea

An MF value is a position on an integer grid: the value of a code is `±K · 2^-h`, where `K` is a small integer (the lattice integer of the code) and `h` is fixed by the format. Because every operand is an integer times a power of two, a sum, a product and a dot product are integer arithmetic. The library accumulates dot products exactly (up to 128-bit integers) and rounds the result once, to the nearest node of the output format. There is no floating-point accumulation, so the order of the additions does not exist as a source of error and the result does not depend on the device, the kernel or the number of threads.

Rounding happens in these places only:

| where | what is rounded | rule |
|---|---|---|
| weight encoding | each element to a node of its block lattice; the tensor scale `t` to float32 | nearest node, ties toward the smaller magnitude; block and row codes by search, see [BSMF](#bsmf-weights) |
| activation encoding | each element to a node of its block lattice | nearest node, ties toward the smaller magnitude, saturating at the top node |
| MF tensor quantizer (`mf_tensor_from_values`, [General MF tensors](#general-mf-tensors)) | each element to a node of its format at the tensor exponent, with the block multiplier if present | nearest node, ties toward the smaller magnitude, saturating; the flags report invalid input and overflow, and without blocks also inexact roundings and underflow |
| product and `mf.ops` operations | the exact result, once | nearest node of MF16 or MF16-A, ties toward the smaller magnitude, saturating |
| conversion to float | MF-A to float32 is exact; MF-A or BSMF to float16 or bfloat16 rounds to nearest | see [Conversion to float](#conversion-to-float) |

No code denotes an infinity or a NaN. The BSMF and MF-A encoders reject non-finite input (see the exceptions in [python.md](python.md#errors) and [torch.md](torch.md#errors)); `mf_tensor_from_values` instead encodes it with flags, as described in [General MF tensors](#general-mf-tensors). A zero magnitude with the sign bit set still denotes zero; the core quantizer preserves that sign, including when a negative nonzero input rounds to zero.

## Element formats

A code of width `w` is a sign bit and a magnitude index `m` of `w - 1` bits. The index splits into a range `G = m / R` and a position `J = m % R`, with `R` positions in each of `H` ranges. A table of steps `D[0..H-1]` gives the lattice integer

```
K(m) = A[G] + J · D[G],    A[0] = 0,    A[g+1] = A[g] + R · D[g]
```

and the value is `±K · 2^-h`.

The table below gives profile U. The range and position counts are the same in profile Q, but its steps, largest `K` and, for the fixed core formats, `h` differ (see [General MF tensors](#general-mf-tensors)).

| format | code width | ranges `H` | positions `R` | knee `m0` | largest `K` | `h` | largest value `K · 2^-h` |
|---|---|---|---|---|---|---|---|
| MF4 | 4 | 4 | 2 | 6 | 8 | 1 | 4 |
| MF6 | 6 | 8 | 4 | 20 | 42 | 3 | 5.25 |
| MF8 | 8 | 16 | 8 | 72 | 182 | 5 | 5.6875 |
| MF16 | 16 | 32 | 1024 | 17 408 | 48 126 | 13 | 5.875 |

There are `2^(w-1)` magnitude indices, so MF4 has 8 magnitudes and MF16 has 32 768.

MF4, MF6 and MF8 are the element formats of BSMF weights. MF8 and MF16 are the element formats of MF8-A and MF16-A activations and of the MF16 and MF16-A outputs. MF6 has no activation or output format. The core library holds every one of the four formats, in both profiles, as a general tensor that can be a weight or an activation (see [General MF tensors](#general-mf-tensors)).

### Profile U

Profile U has no table. The step is 1 up to the knee `m0` and 2 above it:

```
K(m) = m + max(0, m - m0),    m0 = (H/2 + 1) · R
```

MF4 contains `K = 0, 1, 2, 3, 4, 5, 6, 8`; MF6 contains every integer up to 20 and the even integers from 20 to 42. The largest lattice integers 8, 42, 182 and 48 126 are the values of `K` at the top index.

### Profile Q

Profile Q is profile U with a different step table. `D` is stored in the header of the tensor, one byte per range (4, 8 or 16 bytes for BSMF4, BSMF6 and BSMF8), and the tensor says in its header which profile it uses.

- Activations and outputs use profile U.
- Every step is at least 1, and the largest lattice integer of the table is at most 127 for MF4 and 1440 for MF6 and MF8. The encoder and the loader reject a table outside these limits.
- `profile="q"` without `steps`: the encoder fits the table to the weights. It starts from the table of profile U and changes the step of one range at a time by 1 or 2 in either direction. A change is kept when it lowers the squared error of the encoding of a sample of the tensor, the sample being its first 32 rows and its first columns up to 512 (a multiple of the block size). Two searches run on that error, one that tries the moves of all the ranges together and keeps the best of each range, and one that goes through the ranges in order; the table with the lower error is the result. The passes repeat until none improves, at most twelve and six. The search is deterministic and does not depend on the number of threads.
- `profile="q"` with `steps`: the given table is used and no search runs.
- Profile Q helps on weights with heavy tails and changes little on near-Gaussian ones, see [Choosing a format](#choosing-a-format).
- Profile Q exists for BSMF weights and for MF weights without blocks ([MFW](#mf-weights-without-blocks-mfw)); the table of an MFW tensor of width 16 has 32 steps of two bytes.
- The CPU kernel for AVX2 reads both profiles. The lattice integers of profile Q are read from the step table by byte shuffles; MF6 and MF8 of profile Q (lattice integers up to 1440) take the wide arithmetic of MF8, a little slower than profile U. On CUDA, profile Q runs on the tiled GEMM kernel for every number of activation rows; profile U of BSMF also has GEMV kernels for a small number of rows.

## BSMF weights

BSMF (block-scaled MF) is the weight format. A tensor of `rows x cols` values has an element width `w` of 4, 6 or 8 (BSMF4, BSMF6, BSMF8), a block size `b` of 8, 16 or 32, and three scales:

| scale | size | granularity | meaning |
|---|---|---|---|
| tensor scale `t` | float32 | the tensor | the only non-integer scale |
| row code `ρ` | 8 bits | a row | index into a lattice `Q[ρ]` of 256 integers |
| relative code `κ` | 4 bits | a block of `b` values of a row | index into a table `T[κ]` of 16 integers |

The value of an element with lattice integer `K` in block `j` of row `i` is

```
± K · T[κ_ij] · Q[ρ_i] · t / 256
```

- `T[κ] = round(256 · 2^(-q·κ/60))`, `κ = 0..15`, so `T[0] = 256` and `T[15] ≈ 256 · 2^(-q/4)`. `q` is a byte of the header, one per tensor, and the relative code spans `q / 4` octaves. The header accepts `q` from 1 to 32; the encoder chooses it from 3 to 16 (0.75 to 4 octaves).
- `Q` has 32 ranges of 8 positions; the step is 1 in the first three ranges and doubles every two ranges after that. `Q[0] = 0` (a zero row) and `Q[255] = 753 656`.
- `K`, `T` and `Q` are integers; `abs(K · T · Q)` is below `2^36` in profile U and below `2^39` for every accepted profile-Q table. Only `t` is a float.

### Encoder

The encoder takes finite float32 or float64 values (float64 is used as it is, float32 is widened exactly).

1. The maximum magnitude of every block is found. The row code and the tensor scale are chosen so that the largest block of a row lands on the top node of the lattice: `t` is the largest row scale divided by `Q[255]`, rounded to float32, and each row takes the smallest `ρ` whose scale is not below its own.
2. For each candidate `q` from 3 to 16, each block takes the relative code `κ` that gives the smallest squared error after rounding the elements to the nearest node (ties toward the smaller magnitude). This is a search, not the nearest scale: a code that clips the top of a block can win. The `q` with the smallest squared error over the tensor is stored. On equal error the smaller `q` and the smaller `κ` win.
3. Elements are rounded to the nearest node.

A block whose maximum is more than `q / 4` octaves below the maximum of its row cannot take a finer scale than `T[15]`; its small values may round to zero. A row of zeros is stored with zero codes and decodes to zeros.

The bytes of the tensor depend on the values and on the options only. They are the same for every thread count and on every CPU: the AVX2 search and the scalar one do the same float32 operations in the same order. The header, the tensor scale `t` and the steps are those of the reference encoder in Python in the test suite. The code of the scale of a row is that of the reference (the smallest scale that holds the largest block of the row within the top node) or one to two steps from it, where that lowers the squared error of the row: the encoder tries the neighbouring codes, so that a row whose largest block lies just above a scale of the lattice can take the finer one and clip that block, or take the coarser one and give the others a better grid. The range `q` and the relative codes are the result of a search for the smallest squared error, in float32 on the weights divided by the scale of their row: the search skips the codes that a lower bound shows cannot win, so it finds what the plain search over the 16 codes finds (the bytes may differ where two codes tie). A tensor of more than 2^16 elements in blocks that are not zero is searched over the ranges `q` around the one that wins on the weights of language models, widened toward a better range (a tensor of more than 2^20 such elements does this on a sample of about 2^19 of them, and searches the two best ranges on all the rows), so the range may differ from that of the exhaustive search of the reference. The tests allow the squared error to exceed that of the reference by 2 percent; the choice of the row codes can also make it lower. The elements are the nearest nodes at the scales chosen, ties toward the smaller magnitude as far as float32 holds the value. Every tensor decodes with the rules of the format, whatever the search.

### Cost

The stored size is `w + 4/b` bits per weight, plus one byte per row, plus padding (rows to a multiple of 32, columns to a multiple of 32) and a header of 32 bytes (48 for BSMF8 of profile Q):

| format | block 8 | block 16 | block 32 |
|---|---|---|---|
| BSMF4 | 4.5 | 4.25 | 4.125 |
| BSMF6 | 6.5 | 6.25 | 6.125 |
| BSMF8 | 8.5 | 8.25 | 8.125 |

For example, a 512 x 1024 BSMF4 tensor with blocks of 16 occupies 4.258 bits per weight including everything.

## MF weights without blocks (MFW)

MFW is the weight format for tensors that carry no block scale: MF4, MF6, MF8 or MF16, in profile U or profile Q, with one exponent `e` for the whole tensor. The value of an element with lattice integer `K` is

```
± K · 2^e
```

There is no relative code, no row code and no float scale. The product with MF-A activations is the sum of `K_w · K_x` over each block of 32 activations, scaled by the scale byte of that block alone, so the kernels do less work per element than for BSMF of the same width. The cost is the code width itself, 4, 6, 8 or 16 bits per weight, plus the padding of the last group of 32 rows.

- **Exponent.** `e` is a 16-bit integer from -174 to 160. A tensor made from an `mf_tensor` ([c-api.md](c-api.md#mf-tensors)) has `e` equal to the exponent of the tensor less the `h` of its format.
- **Lattice limits.** The largest lattice integer the kernels take is 127 for MF4, 1440 for MF6 and MF8, and 131 071 for MF16. Profile U is far below these (8, 42, 182 and 48 126). A step table of profile Q is rejected when a step is 0 or the top of the lattice exceeds the limit.
- **Profile Q.** The step table `D` is in the header, one byte per range for the widths 4, 6 and 8 (4, 8 and 16 bytes) and two bytes per range for MF16 (32 ranges, 64 bytes). An MFW tensor may carry any table within the lattice limits above; the kernels read that table as it is. MFW made from an `mf_tensor` of a Q format carries the fixed table listed in [General MF tensors](#general-mf-tensors), not one fitted to that tensor.
- **Where they come from.** The C interface makes them from an unblocked `mf_tensor` and keeps the bytes the kernels read with the tensor; `mf_tensor_linear` is the product ([c-api.md](c-api.md#mf-tensors)). In C++ the format is `MfwView` with `ParseMfw`, and the products are `mf::GemmMfw` on the CPU and `mf::cuda::Gemm` and `mf::cuda::LinearMfw` on a device ([cpp.md](cpp.md), [cuda.md](cuda.md)). There is no encoder from floating point for MFW in C++, and the Python package has no MFW tensor.
- **Kernels.** The CPU (AVX2) reads the layout `kDword` and the CUDA kernels read `kLane`; the other layout is converted once, as for BSMF (see [Layouts](#layouts)). On CUDA there is the tiled GEMM kernel for every number of activation rows and no GEMV kernel. All four widths, both profiles and both activation formats have kernels, and every result is the same bits as the scalar reference.
- **Output.** The exact sum is rounded once to MF16-A or to MF16 at the output exponent `ko`, as for BSMF. `ko` can be given, or suggested from the bound of the operands (`SuggestKo`); the largest weight in that bound is the top node of the lattice.

## MF-A: activations and outputs

MF8-A and MF16-A are the activation formats. An MF-A tensor of `rows x cols` values has a code of 8 bits (MF8-A) or 16 bits (MF16-A) per value, one scale byte per block of 32 consecutive values of a row, and an exponent `kx` of the tensor (a 16-bit integer). The cost is 8.25 and 16.25 bits per value.

A scale byte is `c = 8x + i` with `x = 0..15`, `i = 0..7` and bit 7 zero. It stands for the scale `s = (8 + i) · 2^x`. The value of a code with lattice integer `K` in a block with scale `s` is

| format | value | largest value of a block |
|---|---|---|
| MF8-A | `± K · s · 2^(kx-5)` | `182 · 15 · 2^15 · 2^(kx-5)` |
| MF16-A | `± K · s · 2^(kx-16)` | `48 126 · 15 · 2^15 · 2^(kx-16) = 360 945 · 2^kx` |

- `K` is the lattice integer of MF8 or MF16 of profile U. The magnitude index is bits 0 to 6 (MF8-A) or 0 to 14 (MF16-A) of the code, the sign is the top bit.
- The smallest nonzero value of a block at scale byte 0 is `2^(kx-2)` (MF8-A) and `2^(kx-13)` (MF16-A).
- `ActView::Exponent()` returns `kx` for MF8-A and `kx - 11` for MF16-A: the product's shared scaling uses `2^(Exponent()-5)`, and `16 - 5 = 11`. At scale byte 0, `s = 8`, so MF16-A has the static MF16 value `±K · 2^(kx-13)`.
- There are no static activations: the scale of a block cannot be known before the activations exist, and a block with an outlier needs a scale of its own.

### Encoding the activations

The encoder takes a block of 32 values, finds the smallest scale byte at which no value of the block exceeds the top node, and rounds the elements to the nearest node (ties toward the smaller magnitude). A block of zeros has the scale byte 0 and zero codes.

- `kx` not given: the encoder takes the exponent that puts the smallest nonzero block of the whole tensor at scale byte 0, so that no block is rounded to a finer scale than it needs. It reads the whole tensor first. For an all-zero tensor `kx` is 0. The block scales of one tensor span a ratio of `15 · 2^15 / 8 = 61 440`; a tensor whose block maxima span much more than `2^16` saturates its largest blocks.
- `kx` given: a block depends on its own values alone, so a row encodes to the same bytes in every batch. A block whose scale is below byte 0 takes byte 0 (its small values round on the grid of byte 0 and may become zero); a block above the scale of the byte 127 saturates. `kx` must fit 16 bits.

The MF16-A encoder follows the same rule as the output of a product (next section), applied to the exact binary values of the input. The output of a product, taken as the activations of the next product with `kx = ko`, is its own re-encoding: encoding the decoded output with `kx = ko` gives the same codes and scale bytes.

### Outputs

The product of BSMF weights and MF-A activations is accumulated exactly and rounded once into one of two output formats with an output scale `2^ko`:

| format | what is stored | value | largest value |
|---|---|---|---|
| MF16 | one 16-bit code per output | `± K · 2^(ko-13)` | `48 126 · 2^(ko-13)`, about `5.875 · 2^ko` |
| MF16-A | one 16-bit code per output and a scale byte per block of 32 outputs of one token | `± K · s · 2^(ko-16)` | `360 945 · 2^ko` |

- MF16-A is MF16 with a scale byte per block; scale byte 0 is exactly MF16. An MF16-A output is an MF16-A activation tensor with `kx = ko` and is the input of the next product as it is.
- For a block of 32 outputs the scale byte is the smallest one under which the largest output of the block does not saturate. If even the largest scale is too small the byte is 127 and the elements saturate.
- The block of a token covers 32 consecutive output features; the last block of a row with `M` not a multiple of 32 is partial, and the codes and scale bytes after `M` are zero.
- `ko` is the position of the output window. Too small a `ko` saturates the largest outputs; too large a `ko` rounds the smallest to zero (every magnitude at or below `2^(ko-14)` becomes zero in a block that has scale byte 0, including the exact midpoint). The function `suggest_ko` (see [python.md](python.md#suggest_ko)) returns the smallest `ko` under which no output can saturate, from the bound `max|w| · max_n Σ|x_n|`. The outputs of a real product lie well below this bound, and the scale bytes of MF16-A keep full precision down to about `2^-15` of the largest value of a block.

## General MF tensors

The core library (`mf::core`, [cpp.md](cpp.md#the-core-library)) has a tensor of one element format that is not tied to BSMF or MF-A: MF4, MF6, MF8 or MF16, each in profile Q or profile U (eight formats), stored as a packed stream of codes. It can be a weight or an activation, and any two tensors can be multiplied.

- The value of an element is `2^scale · dec(code) · 2^-h`, with an integer tensor exponent `scale` from -160 to 160. A tensor can carry an optional block multiplier: one MF16-U code per block of `block` elements along a row, `S_b = dec(code) · 2^-13`. Without blocks the tensor has one exponent and nothing else.
- Profile Q here uses the fixed step tables below, not a table fitted to the tensor. The Q label alone does not imply these tables for BSMF or arbitrary MFW bytes: those headers carry their own tables.
- The product `D = Q_dst(alpha · A · B^T + beta · C)` accumulates exactly, block multipliers included, and rounds once into the destination format `out` (by default the format of `A`) at the exponent `scale` of the options, ties toward the smaller magnitude.
- Unblocked conversion from floating point operates on the source bits with integer arithmetic. An infinity saturates with its sign to the largest magnitude code and sets an overflow flag; a NaN becomes code 0 and sets an invalid flag. Nonzero inputs rounded to magnitude zero retain their sign. No code is an infinity or a NaN.
- A tensor without blocks is also the weight of a product with MF-A activations: the library turns it into [MFW](#mf-weights-without-blocks-mfw) and runs the integer kernels of the CPU and of CUDA. A tensor with blocks has the portable CPU loop only.
- C++ uses these tensors on the CPU and on CUDA. The C interface has the quantizers and the conversions on the CPU and the products (`mf_tensor_gemm`, `mf_tensor_gemm_acts`, `mf_tensor_linear`) on the CPU and on CUDA ([c-api.md](c-api.md#mf-tensors)); Python has none.

The fixed core profile-Q formats use the same `H` and `R` as profile U, with the following steps and normalization:

| format | steps `D[0..H-1]` | `h` | largest `K = R · sum(D) - D[H-1]` |
|---|---|---|---|
| MF4Q | `1, 2, 5, 12` | 2 | 28 |
| MF6Q | `1, 2, 2, 3, 4, 7, 12, 28` | 5 | 208 |
| MF8Q | `1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 11, 16, 27, 64` | 8 | 1184 |
| MF16Q | `D[g] = 1` for `0 <= g <= 8`, `2` for `9 <= g <= 16`, `4` for `17 <= g <= 31` | 14 | 87 036 |

MF4Q, MF6Q and MF8Q are the M1 tables in the paper's appendix *Element tables*. MF16Q is the library's fixed power-of-two-step example. These are the compiled-in core formats, not a universal choice of profile Q. When an unblocked core tensor becomes MFW, its codes and steps are unchanged and its exponent is `e = scale - h`; MFW stores `e`, so it needs no separate `h` field.

## Conversion to float

This section is about decoding MF tensors into ordinary floating-point buffers,
not about computing products. BSMF `DecodeBsmf` on the CPU and `CastWeights` on
CUDA use double intermediates only for this conversion. GEMM/GEMV read the
packed MF weights directly, accumulate with integer arithmetic and round through
the integer output epilogue; they do not decode the weights to float or double.

| conversion | result |
|---|---|
| MF-A to float32 | exact: `K · s` takes at most 20 bits |
| MF16 or MF16-A output to float32 | exact |
| BSMF to float32 | `K · T` is computed as an integer; `scale = double(Q) · double(t) / 256` and `double(K · T) · scale` are computed in double, then converted to float32, ties to even |
| to float16 | rounded to nearest, ties to even; magnitudes that round above 65 504 become infinity |
| to bfloat16 | rounded to nearest, ties to even |

The conversions of MF-A tensors and of BSMF weights to float32, float16 and bfloat16 give the same bits on the CPU and on CUDA. Converting float to MF-A is the encoding above, not a cast of single values: the scale byte depends on the block.

For BSMF, `Q · t / 256` is exact in double even for a subnormal float32 `t`: the integer `Q` has at most 20 bits and the float32 significand at most 24. The final multiplication can round in double before the cast to float32; this describes the decoder's arithmetic, not a promise of correctly rounding the exact real product directly to float32.

The double intermediates avoid the earlier 24-bit roundings that would occur
if both the scale and the product were computed in float32.

## Layouts

The elements of a BSMF or MFW tensor are stored in one of two layouts. The values are the same; only the order of the 32-bit words differs. The relative codes and the row codes of BSMF do not depend on the layout.

Rows are in groups of 32 (the scale block of the MF16-A output, a warp, four vectors of eight rows). Columns are in chunks of 32 elements. A chunk of one row is `w` words of 32 bits: element `e` of the chunk occupies bits `e · w` to `(e + 1) · w - 1` of the stream of words, bit 0 being the least significant bit of word 0, and the sign being the top bit of a code.

| layout | order of the words | what it is for |
|---|---|---|
| `kLane` (0) | group, chunk, row, word: the words of one row are together | CUDA kernels: a thread that owns a row loads its chunk with one vector load |
| `kDword` (1) | group, chunk, word, row: the words of one index of 32 rows are together | CPU kernels: a vector of eight rows is one load |

- The Python package writes `kDword` for `device="cpu"` and `kLane` for `device="cuda"`. The C++ encoder writes `kLane` unless the options say otherwise, and the C interface takes the layout as an argument.
- A tensor in the other layout runs everywhere, with the same bits. On a CUDA device it is permuted once on upload. On the CPU a tensor in `kLane` runs on the scalar kernel, which is slower than the AVX2 kernel.
- The layout is a byte of the header; a tensor loaded from bytes keeps the layout of the bytes.

## Serialized bytes

All integers are little endian. `to_bytes()` of a tensor returns these bytes, `from_bytes()` loads them, and `mf.torch.Weights` holds them as a `uint8` tensor. The loader validates what it reads: the magic, the reserved bytes, the width, block, shape, `q` (1 to 32), the finiteness of `t`, the step table, and that the bytes are long enough.

### BSMF

Every region starts on a 16-byte boundary.

| region | offset | content |
|---|---|---|
| header | 0 | 32 bytes (profile U) or the next multiple of 16 above `24 + H` (profile Q: 32 for BSMF4 and BSMF6, 48 for BSMF8) |
| row codes | after the header | one byte `ρ` per row, rows rounded up to a multiple of 32 |
| relative codes | after the row codes | nibbles `κ`, low nibble first, see below |
| elements | after the relative codes | the codes of the elements, in the layout of the header |

Header fields:

| offset | size | field |
|---|---|---|
| 0 | 4 | `BSMF` |
| 4, 5, 6 | 1 each | element width `w`, block size `b`, range `q` |
| 7 | 1 | 0 |
| 8, 12 | 4 each | rows, cols (unsigned) |
| 16 | 4 | tensor scale `t` (float32) |
| 20 | 1 | layout: 0 `kLane`, 1 `kDword` |
| 21 | 1 | profile: 0 U, 1 Q |
| 22, 23 | 1 each | 0 |
| 24 | `H` | profile Q: the step table, one byte per range |

With `G = ceil(rows / 32)` and `C = ceil(cols / 32)`:

- The elements take `G · C · 32 · w · 4` bytes.
- The relative codes are stored per group of 32 rows and per unit, a unit being one chunk (blocks of 8: 2 consecutive bytes per row, blocks of 16: 1 byte per row) or two chunks (blocks of 32: 1 byte per row, the even chunk in the low nibble). Within a group they are ordered unit by unit, 32 rows each. For blocks of 8, a row's first byte holds blocks 0 and 1 of the chunk (low nibble first), its second byte blocks 2 and 3; both bytes of row 0 precede both bytes of row 1.
- The last group of rows and the last chunk of columns are padded with zero codes.

The size of a tensor of 70 x 128 values, BSMF4 with blocks of 16 and profile U, is `32 + 96 + 384 + 6144 = 6656` bytes.

```python
import struct
import numpy as np
import mf

rng = np.random.default_rng(0)
w = mf.Weights.encode(rng.standard_normal((70, 128)).astype(np.float32), width=4, block=16)
b = w.to_bytes()
magic, width, block, q, _, rows, cols, t, layout, profile = struct.unpack_from("<4s4B2If2B", b)
print(magic, width, block, rows, cols, layout, profile, len(b))
# b'BSMF' 4 16 70 128 1 0 6656
```

### MFW

Every region starts on a 16-byte boundary. A tensor is the header followed by the elements.

| offset | size | field |
|---|---|---|
| 0 | 4 | `MFWT` |
| 4, 5, 6 | 1 each | element width `w` (4, 6, 8 or 16), layout (0 `kLane`, 1 `kDword`), profile (0 U, 1 Q) |
| 7 | 1 | 0 |
| 8, 12 | 4 each | rows, cols (unsigned) |
| 16 | 2 | exponent `e` (signed, -174 to 160) |
| 18 to 23 | 6 | 0 |
| 24 | `H` or `2H` | profile Q: the step table, one byte per range for `w` up to 8 and two bytes (unsigned, little endian) per range for `w` = 16 |

The header is 32 bytes for profile U and the next multiple of 16 above `24 + H` (or `24 + 2H`) for profile Q: 32 bytes for MFW4 and MFW6, 48 for MFW8, 96 for MFW16. The elements follow the header and take `G · C · 32 · w · 4` bytes, with the groups, the chunks and the layouts of BSMF. The loader rejects a wrong magic, a width other than 4, 6, 8 or 16, a layout or profile byte above 1, a nonzero reserved byte, an exponent outside the range, a table with a step of 0 or a lattice integer above the limit of the width, and a tensor shorter than its header says.

The profile-Q steps in these bytes are authoritative; a loader must not replace them with the fixed core tables above.

### MF-A

| region | offset | content |
|---|---|---|
| header | 0 | 16 bytes |
| codes | 16 | `rows` rows of `align16(cols · w / 8)` bytes; the codes are 1 byte (MF8-A) or 2 bytes (MF16-A, little endian) |
| scale bytes | after the codes | `rows` rows of `align16(cols / 32)` bytes |

The header is `MFAC` (4 bytes), the code width 8 or 16 (1 byte), the value 1 (1 byte: the scale bytes follow the codes), `kx` (signed 16 bits), rows (unsigned 32 bits), cols (unsigned 32 bits). The loader rejects other widths, other values of the byte at offset 5, `cols` not a multiple of 32, `cols` above `2^20` and bytes that are too short.

```python
import struct
import numpy as np
import mf

x = mf.Acts.encode(np.random.default_rng(0).standard_normal((5, 64)), width=16)
magic, width, one, kx, rows, cols = struct.unpack_from("<4sBBhII", x.to_bytes())
print(magic, width, one, rows, cols, len(x.to_bytes()))
# b'MFAC' 16 1 5 64 736
```

The tensors in memory of the caller (the C interface, `mf.torch.Acts`) are the same codes and scale bytes without the header, with the same row strides.

## Limits and alignment

| object | constraint |
|---|---|
| BSMF width | 4, 6 or 8 |
| BSMF block | 8, 16 or 32; `cols` is a multiple of the block |
| BSMF rows | 1 to `2^32 - 1`, not necessarily a multiple of 32 (stored in groups of 32 with zero padding) |
| MFW width | 4, 6, 8 or 16; rows as for BSMF; the exponent is -174 to 160 |
| `cols` of BSMF, MFW or MF-A | 1 to `2^20` |
| CUDA `DeviceWeights` and `DeviceMfw` | additionally `rows < 2^31 - 32` and `cols % 32 == 0`; these are device-constructor limits, not limits of the serialized format |
| MF-A `cols` | a multiple of 32 for every encoder and for every operand of a product |
| operands of a product | the weights and the activations have the same `cols`, so `cols` of the weights is a multiple of 32 as well |
| output features `M` | any number; an output whose `M` is not a multiple of 32 can be decoded but cannot be the operand of another product |
| BSMF and MF-A input values | finite; their encoders reject NaN and infinity |
| MF tensor quantizer input values | NaN becomes code 0 with an invalid flag; infinity saturates with an overflow flag |
| exponent `kx` | 16-bit signed integer |
| empty tensors | a tensor with 0 rows or 0 columns is rejected by the encoders |

A given build of the library may contain a subset of the weight and activation formats (CMake options `MF_WEIGHTS` and `MF_ACTS`, see [build.md](build.md)). A product with a format that the build does not contain fails with the status "not built". The wheel contains all of them.

A BSMF tensor of 70 x 48 values with blocks of 16 can be encoded and decoded on the host: `48 % 16 == 0`, and the last chunk of 32 is padded. It cannot be an operand of the MF-A product or be uploaded as `DeviceWeights`, since those require `cols % 32 == 0`.

## Choosing a format

The cost of a format is its bits per value (above). Its error depends on the width, the block size and the profile. The table shows the relative error `‖W − Ŵ‖ / ‖W‖` of the BSMF encoding (decoded back to float32) of two synthetic 512 x 1024 matrices: a Gaussian one and a Student-t one with 3 degrees of freedom (heavy tails). They show the trends; the numbers on real weights differ, and it is cheap to measure them (`np.linalg.norm(w.decode() - W) / np.linalg.norm(W)`).

| format | bits per weight | Gaussian, U | Gaussian, Q | Student-t, U | Student-t, Q |
|---|---|---|---|---|---|
| BSMF4, block 8 | 4.51 | 0.0646 | 0.0643 | 0.0846 | 0.0720 |
| BSMF4, block 16 | 4.26 | 0.0767 | 0.0767 | 0.1056 | 0.0864 |
| BSMF4, block 32 | 4.13 | 0.0861 | 0.0861 | 0.1296 | 0.1031 |
| BSMF6, block 8 | 6.51 | 0.0150 | 0.0149 | 0.0200 | 0.0177 |
| BSMF6, block 16 | 6.26 | 0.0177 | 0.0177 | 0.0244 | 0.0216 |
| BSMF6, block 32 | 6.13 | 0.0200 | 0.0198 | 0.0295 | 0.0255 |
| BSMF8, block 8 | 8.51 | 0.0038 | 0.0037 | 0.0047 | 0.0045 |
| BSMF8, block 16 | 8.26 | 0.0045 | 0.0044 | 0.0058 | 0.0053 |
| BSMF8, block 32 | 8.13 | 0.0050 | 0.0049 | 0.0071 | 0.0062 |

What follows from the format and from the table:

- **Width.** Each step of 2 bits (4 to 6 to 8) lowers the error by about a factor of 4 at a cost of 2 bits per weight. BSMF4 is the smallest; BSMF8 is the most accurate.
- **Block size.** Blocks of 8 cost 0.25 bits more than blocks of 16 and 0.375 bits more than blocks of 32 and give the lowest error at every width. A smaller block follows the local magnitude better, which matters most on heavy-tailed weights. The paper reports that the block size matters more than the width of the relative code.
- **Profile.** Profile U needs no table and has the fastest kernels. Profile Q lowers the error on heavy-tailed weights (about 15 to 20 percent at BSMF4 in the table) and changes it very little on near-Gaussian ones. Use profile Q when the weights have outliers and the error matters, and accept the slower decode; on CUDA the profile runs on the tiled kernel at every number of activation rows, where profile U of BSMF also has GEMV kernels for a few rows. For weights close to Gaussian use profile U.
- **BSMF or MFW.** BSMF carries a scale per block and per row, so each block of a row uses the grid at its own magnitude. MFW has one exponent for the tensor, so one grid serves every weight, and the dynamic range is the range of the lattice itself: the smallest nonzero value is `D[0] · 2^e` (`2^e` in profile U and the fixed core Q tables) and the largest is `K_max · 2^e`, with `K_max` 8, 42, 182 and 48 126 for MF4, MF6, MF8 and MF16 in profile U (127, 1440, 1440 and 131 071 at most in profile Q). A magnitude at or below `D[0] · 2^(e-1)`, half of the smallest node, rounds to zero: with the largest weight at the top node, that is at or below `D[0] / (2 K_max)` of it. Use MFW when the weights of a tensor lie within that range and the code width itself is the budget: MFW has no scale bits and the kernels do less work per element. Use BSMF when the magnitudes of a tensor spread over more octaves than the lattice covers: the block and row scales then keep the small blocks. The library does not tabulate the error of MFW; measure it on the tensor, as for BSMF.
- **Activations.** MF16-A takes twice the memory of MF8-A and adds no error that matters: the relative error `‖X − X̂‖ / ‖X‖` of the encoding of a 256 x 1024 Gaussian matrix is 2 · 10^-5 for MF16-A and 5.5 · 10^-3 for MF8-A (7 · 10^-3 for a Student-t matrix with 3 degrees of freedom), the latter of the order of the error of BSMF8 weights. The default width is 8 in `mf.Acts.encode` and 16 in `mf.torch.Acts.from_float` and `mf.torch.Linear`.
- **Output.** MF16-A is the output format of `mf.gemm` by default and the only output format of the layer products of `mf.torch`. Use MF16 only when a static output scale `2^ko` is wanted (one 16-bit code per output, no scale bytes).
- **Layout and device.** Encode for the device that runs the product: `device="cpu"` writes `kDword`, `device="cuda"` writes `kLane`.

## Determinism

| comparison | result |
|---|---|
| the same product on the CPU AVX2 kernel, the scalar CPU kernel and a CUDA device | the same codes, scale bytes, float values and exact integers, bit for bit |
| any number of CPU threads | the same bits, for encoding and for products |
| `kLane` and `kDword` tensors of the same weights | the same product bits |
| different CUDA devices | the same bits |
| a row of a batch against the same row alone | the same bits when `kx` and `ko` are given; otherwise `kx` depends on the whole activation tensor and `ko` on its largest row sum, and a row can change with its batch |
| casts of MF-A tensors to float32, float16, bfloat16 | the same bits on the CPU and on CUDA |
| the product against the float32 `x @ w.T` | not bit-identical: the product is exact and rounded once, the float matmul accumulates in float; the two differ by the rounding of the float matmul and by the encoding error of the operands |

The determinism of the product concerns the library kernels. The results of the encoders on CUDA tensors (`mf.torch.Acts.from_float` on a CUDA device) are the same bytes as on the CPU for finite input.
