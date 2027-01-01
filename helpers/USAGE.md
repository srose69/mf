# CUDA diagnostic tools

The tools in `helpers/cuda/` read the compiled CUDA kernels of the library and
tell what limits each one: registers, resident CTAs, memory traffic, use of the
GPU. They run on the GPU in the machine and print one verdict per kernel.

| Tool | Question it answers |
|---|---|
| `regcheck.py` | Does the kernel spill, and do its registers leave room for the wanted CTAs per SM? Which source lines hold the registers? |
| `ctacheck.py` | How many CTAs fit an SM, which resource limits it, how does a launch fill the GPU? |
| `movementcheck.py` | How many bytes does the kernel request, is that more than it needs, do loads and arithmetic overlap? |
| `utilcheck.py` | How much of the DRAM and dp4a peaks does the kernel reach, and what bounds it if neither? |
| `plr.py` | (module) Per-line report of live registers, used by `regcheck.py --plr`. |
| `common.py` | (module) Kernel discovery, GPU query, probe builds, calibration, shared options. |

## Requirements

- The repository, a CUDA toolkit (`cuobjdump`, `nvdisasm`, `nvcc`), `ninja`,
  `c++filt`, and an NVIDIA driver (`libcuda.so.1`) with a GPU that loads
  `sm_61` code.
- The toolkit is taken from `$CUDA_HOME`, default `/usr/local/cuda`.
- Python 3 with the standard library only.
- Every command is run from the repository root:

```
python3 helpers/cuda/<tool>.py [options]
```

- Exit status is 0 when no kernel fails and 1 when at least one does or when
  the tool stops with an error.
- The tools do not read `nvprof` or CUPTI. Loads and times come from the
  probe builds described below.

## Build trees

### `release`

All four tools read the kernel objects of one build tree, `build/release` by
default. `movementcheck.py` and `utilcheck.py` also run
`build/release/bench/probe_cuda` from it.

Configure and build:

```
cmake --preset release
cmake --build --preset release
```

The preset uses Ninja, Release, `g++-14`, `build/release` as the build
directory, and builds CUDA when a CUDA compiler works. The tools find the
objects at `CMakeFiles/mf_cuda_*.dir/instances/cuda/*.cu.o` in the tree. With
no objects they stop with `no kernel objects under <dir>: build the project
first`.

To check fewer formats, configure with `-DMF_WEIGHTS=bsmf4_b16 -DMF_ACTS=mf8a`
(lists separated by `;`). The tools then see only those kernels.
`-DMF_WEIGHTS=none` builds no BSMF kernel: the tools then see the kernels of
the MF weights without blocks only.

### Probe builds: `probe-no-memory`, `probe-count`, `probe-no-compute`

A probe build changes the kernels so that one cost is gone or counted
(`kernels/cuda/common/probe.cuh`). The results of a probe kernel are wrong or
slow, so a probe build is never installed.

| Preset | `MF_PROBE` | The kernels |
|---|---|---|
| `probe-no-memory` | `NO_MEMORY` | Global loads return a hash of the address. Decoding, shared memory traffic and arithmetic stay. |
| `probe-no-compute` | `NO_COMPUTE` | Kernels load, decode and stage the operands in shared memory and stop. The dot products, weighting and folds are replaced by one xor of the operands. |
| `probe-count` | `COUNT` | Every operand load adds its bytes and one call (a warp-level request) to counters, which the kernel adds to `Args::probe`. |

Configure and build a preset by hand:

```
cmake --preset probe-no-memory
cmake --build --preset probe-no-memory
```

The same two commands work for `probe-count` and `probe-no-compute`. Each
preset builds in `build/<preset name>` with CUDA on, tests off, benchmarks on,
install off. Its `bench/probe_cuda` runs the probe variant (see `probe_cuda`
below).

`movementcheck.py` and `utilcheck.py` do not read these three trees. They
configure and build their own probe trees on demand, one per variant and
format pair, in `build/probe/<variant>-bsmf<W>b<B>-mf<X>a` (for example
`build/probe/count-bsmf4b16-mf8a`). Each tree builds only the target
`probe_cuda`, for one weight format and one activation format
(`-DMF_WEIGHTS=bsmf<W>_b<B> -DMF_ACTS=mf<X>a`). The tree of a kernel of the MF
weights without blocks is `build/probe/<variant>-mfw<W>-mf<X>a`; it is
configured with `-DMF_WEIGHTS=none`, which builds no BSMF kernels at all, and
`-DMF_ACTS=mf<X>a`. The compilers and the
CUDA host compiler are read from the `CMakeCache.txt` of the `--build` tree. So
`release` must be configured first. The presets above are for running a probe
variant by hand.

## Common options

Every tool has these (`common.add_common_arguments`).

| Option | Default | Meaning |
|---|---|---|
| `--build DIR` | `build/release` | Build tree with the kernel objects. A relative path is taken from the repository root, not from the current directory. |
| `--filter REGEX` | empty (all kernels) | Python regular expression, searched (not anchored) in the kernel name. |
| `--device N` | `0` | CUDA device number. |
| `--json` | off | Print the result as a JSON list instead of the text table. |

`--device` selects the card in the tool itself and is passed to the probes as
`CUDA_VISIBLE_DEVICES=N`. Leave `CUDA_VISIBLE_DEVICES` unset so that both mean
the same card.

`movementcheck.py` and `utilcheck.py` require `--filter`: they stop without it.

### Kernel names

The tools find kernels by their template arguments, read from the demangled
symbols (`mf::cuda::kernels::<Function><args>`), and name them
`<op>_<weights>_x_<acts>_<shape>_out_<output>`:

| Part | Values |
|---|---|
| `op` | `gemm` for `GemmTile` (BSMF) and `GemmMfwTile64x64`, `GemmMfwTile64x64Bounded` (MF weights without blocks); `gemv` for `GemvWarps`, `GemvWarpsUnbounded`, `GemvCtaMf16a`. |
| `weights` | `bsmf<W>b<B>`: width W (4, 6, 8) and block B (8, 16, 32); `bsmf<W>b<B>q` for the weights of profile Q (tile kernels only). `mf<W>`: MF weights without blocks of width W (4, 6, 8, 16); `mf<W>q` for profile Q (tile kernels only). |
| `acts` | `mf8a` or `mf16a`: the activation format. |
| `shape` | GEMM of MF weights: `tile64x64`. BSMF GEMM: `tile<rows>x<tokens>_acc64` or `_acc96` (the CTA tile and the accumulator words). GEMV: `t<tokens>_r<rows per warp>`; for `GemvCtaMf16a`: `t<tokens>_cta<threads>`. |
| `output` | `mf16`, or `mf16a` for the MF16-A output. |

Examples of the form: `gemv_bsmf4b16_x_mf8a_t5_r2_out_mf16`,
`gemv_bsmf4b16_x_mf16a_t2_cta512_out_mf16a`,
`gemm_mf16q_x_mf8a_tile64x64_out_mf16a`. Select with `--filter`:
`--filter 'bsmf4b16_x_mf8a'`, `--filter '_t[1-4]_'`, `--filter 'tile64x64'`,
`--filter '^gemm_mf[0-9]'` (the MF weights without blocks).

The template arguments of the kernels (`common.Kernel`): `GemmTile` has
`<width, block, activation bits, profile Q, three-word accumulators, MF16-A
output>`, `GemmMfwTile64x64*` `<width, MF16-A output, activation bits, profile
Q>`, `Gemv*` `<width, block, tokens, rows per warp, activation bits>`. The MF
weights have no block (the tools take 32, the chunk) and no GEMV kernel.

Threads per CTA: 128 for `GemmTile`, `GemvWarps` and `GemvWarpsUnbounded`, 256
for the tile of the MF weights, `32 / rows_per_warp * 32` for `GemvCtaMf16a`.

`GemmTile` is the BSMF GEMM in one kernel (128 threads, launch bounds for four
CTAs per SM): a CTA computes 64 weight rows x 32 tokens (32 rows with two weight
planes: MF8 and MF6 of profile Q), and 16 tokens with the three-word
accumulators that rows beyond the bound of `GemmConfig::kMaxCols64` need. It
reads the packed activation codes and rounds the outputs in the CTA, from the
sums in shared memory, so that no sums leave it. Its name is
`gemm_<weights>_x_<acts>_tile<rows>x<tokens>_acc64_out_<output>` (or `acc96`).

### Files the tools write

| Path | Written by | Content |
|---|---|---|
| `build/probe/<variant>-bsmf<W>b<B>-mf<X>a/` or `build/probe/<variant>-mfw<W>-mf<X>a/` | `movementcheck.py`, `utilcheck.py` | The probe build tree of the format pair (BSMF, or MF weights without blocks). Kept between runs. |
| `build/probe/calibration-<GPU name>.json` | `movementcheck.py`, `utilcheck.py` | The DRAM and dp4a ceilings of the GPU (spaces of the name become `_`). Made on the first run on that GPU and read afterwards. Delete it to measure again. |
| a temporary directory | `ctacheck.py`, `utilcheck.py`, `regcheck.py --plr` | The extracted cubin or the recompiled cubin. Removed at exit. |

Nothing else is written. Results go to standard output; errors go to
standard error.

## regcheck.py

Question: does a kernel spill, and do its registers leave room for the wanted
number of CTAs per SM?

```
python3 helpers/cuda/regcheck.py [--build DIR] [--filter REGEX]
    [--device N] [--json] [--min-ctas 2] [--plr] [--all] [--top 6]
```

Needs: `release`. With `--plr` also `ninja` on the path and `nvcc`.

| Option | Default | Meaning |
|---|---|---|
| `--min-ctas N` | `2` | CTAs per SM that the registers must allow. |
| `--plr` | off | For every failing kernel print the per-line report of `plr.py`. |
| `--all` | off | List the passing kernels too. |
| `--top N` | `6` | Lines per section of the per-line report. |

The register limit of a kernel is
`min(255, registers per SM / min-ctas / threads, rounded down to a multiple of 8)`.
The registers per SM come from the GPU.

Columns:

| Column | Meaning |
|---|---|
| `kernel` | The kernel name. |
| `thr` | Threads per CTA. |
| `regs` | Registers per thread, from `cuobjdump --dump-resource-usage`. |
| `max` | The register limit above. |
| `stack` | Bytes of stack frame (spill). |
| `smem` | Bytes of static shared memory per CTA. |
| `verdict` | `ok`, or the problems joined by `; `: `SPILL <n> B stack` (stack or local memory in use), `REGS <regs> > <max>`. |

The last line is `<n> kernels, <f> failing`. Without `--all` only failing
kernels are listed. With `--json` all kernels are printed, with the keys
`kernel`, `regs`, `stack`, `smem`, `limit`, `problems`; `--plr` is ignored.

Per-line report under a failing kernel (see `plr.py` for what the lines are):

- `live registers peak at <p> (limit <l>)`
- `spill stores and loads (STL, LDL) at:` and `live registers within 2 of the limit at:`,
  each followed by up to `--top` pairs of lines:
  `<file>:<line>  <p> live, <n> spill instr|instr  <function>` and
  `call chain: <function> (<file>:<line>) <- ...`
- `suggest (<function>): <what to change>`

Example:

```
python3 helpers/cuda/regcheck.py --filter 'bsmf4b16_x_mf8a_t5' --all --plr
```

```
<GPU name>: <n> registers per SM, >= 2 CTAs per SM
kernel                                                     thr regs  max stack   smem  verdict
gemv_bsmf4b16_x_mf8a_t5_r1_out_mf16                        128   <r>  <l>   <s>    <b>  ok
gemv_bsmf4b16_x_mf8a_t5_r2_out_mf16                        128   <r>  <l>   <s>    <b>  REGS <r> > <l>
    live registers peak at <p> (limit <l>)
    live registers within 2 of the limit at:
    include/...:<line>                           <p> live,  <n> instr  <function>
        call chain: <function> (<file>:<line>) <- <function> (<file>:<line>)
    suggest (<function>): <advice>
<n> kernels, <f> failing
```

## ctacheck.py

Question: how many CTAs of the kernel are resident on an SM, what limits it,
and how does a launch fill the GPU?

```
python3 helpers/cuda/ctacheck.py [--build DIR] [--filter REGEX]
    [--device N] [--json] [--min-ctas 2] [--shape M,N,K] [--all]
```

Needs: `release`.

| Option | Default | Meaning |
|---|---|---|
| `--min-ctas N` | `2` | CTAs per SM that must fit. A kernel below it fails. |
| `--shape M,N,K` | none | A product to analyse: M weight rows, N tokens, K row length (integers separated by commas). |
| `--all` | off | List the passing kernels too. |

The count of CTAs is the answer of the driver's occupancy API
(`cuOccupancyMaxActiveBlocksPerMultiprocessor`) for the compiled kernel on the
installed GPU. The tool also computes, for each resource alone, how many CTAs
it allows (registers, shared memory, threads, blocks) and names the smallest.

Columns:

| Column | Meaning |
|---|---|
| `kernel` | The kernel name. |
| `thr` | Threads per CTA. |
| `CTAs` | Resident CTAs per SM, from the driver. |
| `occ` | `CTAs * thr / max threads per SM`. |
| `limited by` | `registers`, `shared memory`, `threads` or `blocks`. When the model and the driver differ the text adds `(model says <a>, driver <b>)`. |

A failing kernel is followed by `suggest: <what to change>`, chosen by the
limiting resource (fewer registers per thread, less shared memory per CTA,
fewer threads, or the hardware limit of resident CTAs).

With `--shape`, a failing kernel (or every listed kernel with `--all`) gets a
line `launch (<M>, <N>, <K>): <g> CTAs, <r> resident, <w> waves, last wave <f> full`:

- `g`: the CTAs of the grid. GEMM tile: `ceil(M/64) * ceil(N/64)`. GEMV:
  `ceil(M / (threads/32 * rows per warp))`. `GemvCtaMf16a`: `ceil(M/32)`.
- `r`: resident CTAs of the GPU, `CTAs * SMs`.
- `w`: `g / r`; `1.00` for `GemvCtaMf16a`, which is persistent.
- `f`: the fill of the last wave (`100%` when `w` is whole).

Two more suggestion lines follow when `w > 1` and the last wave is under half
full, and when `w < 1`. A GEMV kernel ignores N and K of `--shape`.

The last line is `<n> kernels, <f> below <min-ctas> CTAs per SM`. With
`--json` all kernels are printed, with the keys `kernel`, `ctas`, `limiter`,
`failed`; `--shape` is ignored.

Example:

```
python3 helpers/cuda/ctacheck.py --filter 'tile64x64' --all --shape 14336,512,4096
```

```
<GPU name>: <n> SMs, <t> threads, <s> KB shared memory per SM
kernel                                                     thr CTAs   occ  limited by
gemm_bsmf4b16_x_<acts>_tile64x64_out_mf16                  256  <c>  <p>%  registers
    launch (14336, 512, 4096): <g> CTAs, <r> resident, <w> waves, last wave <f>% full
<n> kernels, <f> below 2 CTAs per SM
```

## movementcheck.py

Question: how many bytes does the kernel request from memory, is it more than
its structure needs, how long are the memory path and the compute path, and do
they overlap?

```
python3 helpers/cuda/movementcheck.py --filter REGEX
    [--build DIR] [--device N] [--json] [--m 14336] [--k 4096]
    [--tile-tokens 512] [--reps 15] [--max-amp 0.0] [--detail]
```

Needs: `release` (kernel objects and `bench/probe_cuda`), plus the probe trees
`no_memory`, `no_compute` and `count` of every format pair selected by
`--filter`, which the tool builds on first use (see Build trees). The GPU runs
the probes, so it must be free.

| Option | Default | Meaning |
|---|---|---|
| `--filter REGEX` | required | The kernels to analyse. |
| `--m N` | `14336` | Weight rows of the product. |
| `--k N` | `4096` | Row length of the product. |
| `--tile-tokens N` | `512` | Tokens of a GEMM tile kernel. A GEMV kernel runs with its own number of tokens. |
| `--reps N` | `15` | Timed runs per build. |
| `--max-amp X` | `0.0` (off) | Also fail a kernel that requests more than `X` times the compulsory bytes. |
| `--detail` | off | Print the detail of the passing kernels too. |

For each kernel the tool runs `probe_cuda` four times on random tensors:

| Run | Build | Gives |
|---|---|---|
| kernel | `release` | Median time of `--reps` cold runs; sizes of weights and activations. |
| memory path | `no_compute` | Median cold time of the kernel that only loads and stages. |
| compute path | `no_memory` | Median cold time of the kernel without global loads. |
| count | `count` | One run: bytes and calls of the operand loads. |

"Cold" means the L2 cache is flushed by a write of four times its size before
every run, so the weights come from DRAM. Bandwidth is judged against the DRAM
ceiling measured by `probe_cuda --calibrate dram` (cached in the calibration
file).

Quantities:

| Name | Meaning |
|---|---|
| compulsory | Weight payload bytes plus activation bytes (planes and scales). |
| requested | Bytes of operand loads counted by the `count` build. |
| calls | Warp-level load requests counted by the `count` build. |
| structure needs | GEMM: `weights * ceil(N/64) + activations * ceil(M/64)` (every CTA loads its tiles once). GEMV: `weights + activations * ceil(M / rows per warp)` (every warp loads its rows and all the activations once). |
| overlap | `(memory + compute - kernel) / min(memory, compute)`: the share of the shorter phase that runs under the longer one. |
| bandwidth | compulsory / kernel time. |

Output: one line `<name>: ok` or `<name>: FAIL` per kernel. A failing kernel,
or any kernel with `--detail`, gets these lines:

```
    loaded    <x> MB in <c> calls (<b> B per call); compulsory <y> MB (x<r>); structure needs <z> MB (x<r>)
    time      kernel <t> us | memory path <t> us | compute <t> us | overlap <p>% | <g> GB/s of <c>
    problem   <TAG> <text>
    suggest   <what to change>
```

The ratios after `compulsory` and `structure needs` are `requested` over that
value. The header line is `<GPU name>: DRAM ceiling <c> GB/s, L2 <n> MB; M=<m> K=<k>`
and the last line is `<n> kernels, <f> failing`.

Problem tags:

| Tag | Condition |
|---|---|
| `REDUNDANT` | `requested` is more than 1.05 times `structure needs`. A load is issued twice for the same bytes. |
| `CACHED` | bandwidth is more than 1.05 times the DRAM ceiling: the data came from a cache and the time is not that of the kernel. |
| `SERIAL` | overlap is under 50% and the shorter phase is more than 10% of the kernel time. Loading and computing alternate. |
| `AMP` | only with `--max-amp`: `requested` is more than `X` times compulsory. |
| `SMALL` | the weights are under 4 times the L2 size: the numbers are cached. Raise `--m` or `--k`. |

`suggest` lines exist for `REDUNDANT`, `SERIAL` and `AMP`, and differ for GEMM
and GEMV.

With `--json` all kernels are printed, with the keys `kernel`, `t_full_us`,
`t_memory_us`, `t_compute_us`, `overlap`, `compulsory`, `requested`, `minimum`,
`calls`, `bandwidth_gbs`, `dram_ceiling_gbs`, `problems`.

Example:

```
python3 helpers/cuda/movementcheck.py --filter 'bsmf4b16_x_mf8a_t5_r2' --detail
```

```
<GPU name>: DRAM ceiling <c> GB/s, L2 <n> MB; M=14336 K=4096
gemv_bsmf4b16_x_mf8a_t5_r2_out_mf16: ok
    loaded    <x> MB in <c> calls (<b> B per call); compulsory <y> MB (x<r>); structure needs <z> MB (x<r>)
    time      kernel <t> us | memory path <t> us | compute <t> us | overlap <p>% | <g> GB/s of <c>
1 kernels, 0 failing
```

## utilcheck.py

Question: how much of the DRAM and dp4a peaks does the kernel reach, and when
neither is near its peak, what bounds the kernel?

```
python3 helpers/cuda/utilcheck.py --filter REGEX
    [--build DIR] [--device N] [--json] [--m 14336] [--k 4096]
    [--tile-tokens 512] [--reps 15] [--min-util 0.5] [--min-ctas 2]
    [--max-tail 0.1] [--detail]
```

Needs: `release` and the probe trees `no_memory` and `no_compute` of every
format pair selected (built on first use). The `count` tree is not used. The
GPU runs the probes, so it must be free.

| Option | Default | Meaning |
|---|---|---|
| `--filter REGEX` | required | The kernels to analyse. |
| `--m N` | `14336` | Weight rows of the product. |
| `--k N` | `4096` | Row length of the product. |
| `--tile-tokens N` | `512` | Tokens of a GEMM tile kernel. A GEMV kernel runs with its own number of tokens. |
| `--reps N` | `15` | Timed runs per build. |
| `--min-util X` | `0.5` | The busier of DRAM and dp4a must reach this share of its ceiling. |
| `--min-ctas N` | `2` | CTAs per SM that the kernel must reach. |
| `--max-tail X` | `0.1` | The share of SM time that an incomplete last wave may leave idle. |
| `--detail` | off | Print the detail of the passing kernels too. |

Quantities (times are median cold times, as in `movementcheck.py`: kernel from
the `release` probe, memory path from `no_compute`, compute path from
`no_memory`):

| Name | Meaning |
|---|---|
| `DRAM` | (weight + activation + output bytes) / kernel time, over the DRAM ceiling measured on this GPU. |
| `dp4a` | The integer operations the format needs, over the kernel time, over the dp4a ceiling measured on this GPU. Operations: `2 * M * N * K * weight planes * activation planes`. Weight planes: 3 for MF16 weights, 2 for MF8 weights and for MF6 weights of profile Q, else 1. Activation planes: 2 for MF8-A, 3 for MF16-A. |
| `of the compute path` | The same operations over the compute path time: the share of the compute path that dp4a fills. The rest is decoding, weighting, shifts and carries. |
| `CTAs per SM`, `waves`, `last` | From the occupancy API of the driver, as in `ctacheck.py`, for the shape `M x tokens x K`. |

The limiter, in this order:

1. `DRAM` or `dp4a`: the larger of the two, when it reaches `--min-util`.
2. `instructions other than dp4a`: the compute path is at least 85% of the kernel time.
3. `memory latency`: the memory path is at least 85% of the kernel time.
4. `loads and compute in series`: otherwise.

Output: `<name>: ok` or `<name>: FAIL` per kernel. A failing kernel, or any
kernel with `--detail`, gets:

```
    DRAM <p>% | dp4a <p>% (of the compute path <p>%) | limiter: <limiter>
    time      kernel <t> us | memory path <t> us | compute <t> us
    SMs       <c> CTAs per SM (<p>% threads), grid <g> CTAs over <r> resident: <w> waves, last <f>% full
    problem   <TAG> <text>
    suggest   <what to change>
```

The header line is
`<GPU name>: DRAM ceiling <c> GB/s, dp4a ceiling <t> Top/s; M=<m> K=<k>` and
the last line is `<n> kernels, <f> failing`.

Problem tags:

| Tag | Condition |
|---|---|
| `IDLE` | the larger of `DRAM` and `dp4a` is under `--min-util`. The text names the limiter. |
| `LOW-CTA` | fewer than `--min-ctas` CTAs per SM. No other CTA covers the latency of the barriers and loads. |
| `TAIL` | the idle share of SM time, `(ceil(w) - w) / ceil(w)`, is over `--max-tail`. |
| `CACHED` | `DRAM` is over 105%: the data came from a cache. |

`suggest` lines exist for each tag. For `IDLE` they depend on the limiter:
the share of the compute path that is not dp4a, more bytes in flight, or
overlapping the loads of the next step with the arithmetic of this one.

With `--json` all kernels are printed, with the keys `kernel`, `t_full_us`,
`t_memory_us`, `t_compute_us`, `dram`, `dp4a`, `dp4a_of_compute`,
`ctas_per_sm`, `occupancy`, `grid`, `resident`, `waves`, `last_wave`,
`limiter`, `problems`. `dram` and `dp4a` are fractions, not percents.

Example:

```
python3 helpers/cuda/utilcheck.py --filter 'gemv_bsmf4b16_x_mf8a_t5_r2' --detail
```

```
<GPU name>: DRAM ceiling <c> GB/s, dp4a ceiling <t> Top/s; M=14336 K=4096
gemv_bsmf4b16_x_mf8a_t5_r2_out_mf16: ok
    DRAM <p>% | dp4a <p>% (of the compute path <p>%) | limiter: <limiter>
    time      kernel <t> us | memory path <t> us | compute <t> us
    SMs       <c> CTAs per SM (<p>% threads), grid <g> CTAs over <r> resident: <w> waves, last <f>% full
1 kernels, 0 failing
```

## plr.py

A module, not a command. `regcheck.py --plr` calls it for the failing kernels.
It answers: on which source lines, in which functions and through which call
chain are the live registers of a kernel, and what to change.

Steps of `plr.analyze(build, kernel, limit)`:

1. Recompile the source of the kernel's object to a cubin with the command
   the build uses (`ninja -C <build> -t commands <object>`), with `-cubin` and
   `-lineinfo` added and the code generation reduced to the one `sm_<arch>`.
2. `nvdisasm -plr -lrm count -c` gives the number of live registers at every
   instruction address.
3. `nvdisasm -gi -c` gives the chain of inlined source lines of every
   instruction, innermost first.
4. Join by address. For each instruction the innermost `file:line` is its
   spot.

A spot is reported in two lists: instructions with `live >= limit - 2`
(`live registers within 2 of the limit`), and instructions that are `STL` or
`LDL` (`spill stores and loads`). Each spot has the `file:line`, the peak
live registers over its instructions, the number of those instructions, the
function that contains the line, and the call chain of the peak instruction.
Spots are sorted by peak, then by instruction count. The function of a line is
the first name after the nearest `MF_DEVICE`, `MF_HOST_DEVICE` or `__global__`
line above it; lines of the CUDA toolkit are shown as `[<file name>]`.

`plr.format_report(report, limit, top=6)` prints the text shown under
`regcheck.py`. The suggestion is chosen for the function that occurs most
among the spill spots (the near-limit spots when there is no spill). Functions
with their own advice: `LoadWeights`, `LoadActivations`, `AccumulatePart`,
`ComputeChunk`, `FindScaleBytes`, `RoundAndStore`, `StoreStaticOutputs`,
`Load`, `ProcessToken`, `LoadChunk`, `ReduceOverLanes`, `GemvSums`, `Fold`,
`AddProduct`, `StageTile`, `DotWords`, `Dp4a`, `Dot`. Any other function gets a
general advice: process one plane or one part at a time and stage in shared
memory in the order the next instruction reads it. The table is `plr.ADVICE`;
add an entry there for a new function.

## common.py

A module, not a command. It holds what the four tools share:

- `add_common_arguments`: the options `--build`, `--filter`, `--device`,
  `--json`; `build_dir`: the build tree as an absolute path.
- `find_kernels(build, pattern)`: reads `cuobjdump --dump-resource-usage` of
  every kernel object in parallel, demangles the symbols with `c++filt`, and
  returns `Kernel` records (`symbol`, `function`, template `args`, object,
  `regs`, `stack`, `smem`, `local`, and derived `name`, `threads`, `op`,
  `tokens`, `rows_per_warp`) sorted by name.
- `Gpu`: the installed GPU through the driver API (`ctypes`, `libcuda.so.1`):
  name, SM count, threads, shared memory and registers per SM, L2 size, and
  `ctas_per_sm` (the occupancy API).
- `extract_cubin(obj)`: the cubin embedded in an object, for the occupancy
  query.
- `compile_command`, `compile_cubin`: the build's `nvcc` command for an object,
  and its recompilation to a cubin with line info (used by `plr.py`).
- `probe_binary(build, variant, kernel)`: the path of `probe_cuda` for
  `full`, `no_memory`, `no_compute` or `count`; builds the probe tree when it
  does not exist.
- `probe_arguments(kernel, m, k, tile_tokens)`: the `probe_cuda` options that
  run exactly that kernel. A tile kernel gets `--n <tile-tokens> --tile-only`;
  a GEMV kernel gets its own `--n <tokens>` and, except `GemvCtaMf16a`,
  `--rows-per-warp`.
- `run_probe(binary, arguments, device)`: runs a probe with
  `CUDA_VISIBLE_DEVICES=<device>` and merges the JSON lines of its output.
- `calibration(build, gpu, device)`: the DRAM and dp4a ceilings, measured once
  with `probe_cuda --calibrate dram|dp4a` and cached.

## probe_cuda

The tools call `bench/probe_cuda` (`bench/probe_cuda.cu`). It runs one
product on random tensors and prints JSON lines, or measures a ceiling.

```
probe_cuda --w 4 --b 16 --x 8 --out a --m 14336 --n 8 --k 4096
           [--reps 30] [--once] [--tile-only] [--rows-per-warp R]
           [--profile u|q] [--mfw]
probe_cuda --calibrate dram|dp4a
```

| Option | Default | Meaning |
|---|---|---|
| `--w`, `--b` | `4`, `16` | Weight width (4, 6, 8; 16 with `--mfw`) and block (8, 16, 32; not used with `--mfw`). |
| `--mfw` | off | Run the MF weights without blocks (`formats/mfw.hpp`) instead of BSMF; only the GEMM tile reads them. |
| `--x` | `8` | Activation bits: 8 for MF8-A, 16 for MF16-A. |
| `--out` | `s` | `a` for the MF16-A output; any other value for MF16. |
| `--m`, `--n`, `--k` | `14336`, `1`, `4096` | Weight rows, tokens, row length. |
| `--reps` | `30` | Cold and warm runs timed. Three untimed runs come first. |
| `--once` | off | One cold run; with the `count` build prints `loaded_bytes` and `load_calls`. |
| `--tile-only` | off | Run the GEMM tile instead of the GEMV kernels. |
| `--profile` | `u` | `q` for weights of profile Q (random valid steps; the GEMM tile only). |
| `--rows-per-warp R` | `0` (the kernel's choice) | Rows per warp of the GEMV kernel. |
| `--calibrate dram` | | Prints `dram_gbs`, the best of eight streaming reads of 512 MiB. |
| `--calibrate dp4a` | | Prints `dp4a_tops`, the best of five runs of independent dp4a chains. |

The result line has `device`, `w`, `b`, `x`, `out`, `m`, `n`, `k`,
`weight_bytes`, `act_bytes`, `out_bytes`, `cold_min_us`, `cold_med_us`,
`warm_min_us`, `warm_med_us`. "Cold" flushes the L2 cache before every run;
"warm" runs the product again at once.

## How the tools fit together

```
common.py   kernels, GPU, probes, calibration, options
   |
   +-- regcheck.py ---- plr.py     registers and spills; --plr names the lines
   +-- ctacheck.py                 resident CTAs and launch waves
   |      \
   |       +-- utilcheck.py        DRAM, dp4a, SMs; calls ctacheck.waves
   +-- movementcheck.py            bytes requested, memory and compute overlap
```

A pass over a kernel:

1. `regcheck.py`: no spills, registers within the limit. On a failure
   `--plr` gives the lines.
2. `ctacheck.py`: the CTAs per SM, with `--shape` the waves.
3. `movementcheck.py`: the bytes requested against the structure, and the
   overlap of the memory path and the compute path.
4. `utilcheck.py`: the share of the DRAM and dp4a peaks, and the limiter.

The suggestions point to each other: `ctacheck.py` and `utilcheck.py` send the
register questions to `regcheck.py --plr`, and `utilcheck.py` sends the
overlap question to `movementcheck.py`.
