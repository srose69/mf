# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Speed of the products of a linear layer in several formats of the weights.

`--formats` names the formats (bsmf4:8, mf8u:0, q4_K, ...; see llama_model.py)
and `--acts` the MF-A widths of the activations that the formats of MF run
with. For every matrix shape (`--shapes`, by default the matrices of the model
`--config`) and format, `--matrices` distinct matrices of random weights are
resident on the device, and their products with each of `--tokens` rows of
activations are run one after another without the host waiting between them: a
run of launches, as the layers of a model are. One token is the decode of a
model (a product of a matrix and a vector, limited by the reading of the
weights) and 128 are its prefill (a product of two matrices). The activations
are in place and the weights are not moved; there is no attention and no other
operation. After a warm-up the run is repeated for at least 25 ms in each of 7
timings, and the best counts (as in bench/bench_cuda.cu). The time is that of
one product; `Gop/s` is 2 rows tokens cols / time and `GB/s` the bytes of the
weights of the matrix (the bits of the format) over the time, which is what a
decode is measured against: the peak DRAM bandwidth of the device. At one
token the product of a small matrix takes a few microseconds, and what is timed
for MF is the call from Python, so the cost of the call is part of it.

What is timed differs by format, as the tools do:

  - BSMF weights: the public call `F.linear(acts, weights)` of mf.torch with the
    output scale fixed (from the first product), MF16-A output;
  - mf.Tensor: the same call, but the output scale is chosen from the result, so
    each call reads it back and waits;
  - a quant of llama.cpp (`--llama-bin`): the graph of the products in the
    backend of ggml, with the float activations that the kernels round
    themselves; the output is float32.

Run it on an idle device (the clocks and the load are printed first) and
`CUDA_VISIBLE_DEVICES=<id>` to pick one.

Usage (after `pip install "multifloat[torch]"`):

    python3 examples/bench.py [--config llama-3.2-1b] [--device cuda:0]
                              [--tokens 1,128] [--shapes 8192x2048,4096x4096]
                              [--formats bsmf4:8,bsmf4:16,bsmf6:16,q4_K]
                              [--acts 16,8] [--matrices 8]
                              [--llama-bin build/bin [--llama-device cuda]]
"""
import argparse
import subprocess
import time

import torch
import torch.nn.functional as F

import mf
import mf.torch as mft
from llama_model import (
    CONFIGS,
    Config,
    activation_widths,
    add_format_arguments,
    draw,
    make_format,
    open_ggml,
    sync,
)

TIMINGS, TIMING_SECONDS = 7, 25e-3

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="llama-3.2-1b", choices=CONFIGS)
parser.add_argument("--device", default="cuda" if mf.has_cuda() else "cpu")
parser.add_argument(
    "--tokens",
    default="1,128",
    help="rows of activations: 1 is a decode, more are a prefill",
)
parser.add_argument(
    "--shapes",
    help="matrices as ROWSxCOLS, for example 4096x4096,14336x4096 (default: "
    "the distinct matrices of --config)",
)
parser.add_argument("--matrices", type=int, default=8)
add_format_arguments(parser, "bsmf4:8,bsmf4:16,bsmf6:16,bsmf8:16", "16,8")
args = parser.parse_args()

device = torch.device(args.device)
if args.shapes:
    shapes = [
        tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")
    ]
else:
    cfg = Config(args.config)
    shapes = sorted(set(cfg.shapes().values()), reverse=True)
token_counts = [int(t) for t in args.tokens.split(",")]
ggml = open_ggml(args, device)
formats = [make_format(s, device, ggml) for s in args.formats.split(",")]
widths = activation_widths(args)


def best_seconds(run, where):
    """The least time of one call of `run` over the timings."""
    run()  # warm-up: the kernels, the clocks
    sync(where)
    best = float("inf")
    for _ in range(TIMINGS):
        count, start = 0, time.perf_counter()
        while time.perf_counter() - start < TIMING_SECONDS:
            run()
            count += 1
        sync(where)
        best = min(best, (time.perf_counter() - start) / count)
    return best


def mf_seconds(weights, acts, tokens, where):
    """Seconds of one product of the matrices of MF with MF-A activations."""
    rows = draw(7, tokens, weights[0].shape[1]).to(where)
    x = mft.Acts.from_float(rows, width=acts)
    for w in weights:  # the first use: the copy to the device
        y = F.linear(x, w)
        if isinstance(w, mft.Weights):
            w.ko = y.kx  # the output scale of this product, fixed
    sync(where)

    def run():
        for w in weights:
            F.linear(x, w)

    return best_seconds(run, where) / len(weights)


def ggml_seconds(products):
    products.set_input(draw(7, products.tokens, products.cols).numpy())
    return best_seconds(products.compute, ggml.device) / args.matrices


if device.type == "cuda":
    query = "name,utilization.gpu,clocks.sm,temperature.gpu"
    idle = subprocess.run(
        ["nvidia-smi", f"--id={device.index or 0}", f"--query-gpu={query}"]
        + ["--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    print(f"device: {idle.stdout.strip() or device}")
print(
    f"{args.matrices} matrices of a shape in a run, "
    f"best of {TIMINGS} timings of {TIMING_SECONDS * 1e3:.0f} ms"
)
print(
    f"{'format':28s} {'rows':>6s} {'cols':>6s} {'tokens':>6s} {'bits':>5s} "
    f"{'us':>9s} {'Gop/s':>9s} {'GB/s':>7s}"
)
for rows, cols in shapes:
    for fmt in formats:
        fmt.seconds, fmt.bytes, fmt.count = 0.0, 0, 0
        host = [draw(j, rows, cols) for j in range(args.matrices)]
        if fmt.native:
            weights = [fmt.quantize(w) for w in host]
        for tokens in token_counts:
            if fmt.native:
                runs = [
                    (
                        f"{fmt.label} + A{a}",
                        mf_seconds(weights, a, tokens, fmt.device),
                    )
                    for a in widths
                ]
            else:
                products, _ = ggml.matrices(fmt.kind, host, tokens)
                fmt.bytes = products.size
                fmt.count = sum(w.numel() for w in host)
                runs = [(f"{fmt.label} (llama.cpp)", ggml_seconds(products))]
            for label, seconds in runs:
                ops = 2.0 * rows * tokens * cols
                read = rows * cols * fmt.bits() / 8
                print(
                    f"{label:28s} {rows:6d} {cols:6d} {tokens:6d} "
                    f"{fmt.bits():5.2f} {seconds * 1e6:9.1f} "
                    f"{ops / seconds / 1e9:9.1f} {read / seconds / 1e9:7.1f}",
                    flush=True,
                )
        del host
