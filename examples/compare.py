# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""What the formats of the weights lose: the model of forward.py in several
formats side by side, and in float.

`--formats` names the formats (bsmf4:8, mf6u:32, q4_K, ...; see
llama_model.py) and `--acts` the MF-A widths of the activations that the formats
of MF run with (one run for each). The weights are random and regenerated for
every layer, so the same layer runs in float and in every format, and the
difference of the hidden states from the float model is printed after each one.
A table at the end puts bits per weight, quantization time, time of the
products and of the forward, and the difference from float of the hidden state,
of the logits and of the predicted token side by side.

With `--llama-bin` (the binary of a llama.cpp build, or its directory) the
types of llama.cpp can be named among the formats: the same weights are
quantized by the quantizers of the libggml-base library beside the binary (what
`llama-quantize` writes, without an importance matrix) and the products run in
the backend of ggml, CUDA or CPU (`--llama-device`), with its kernels.
`--formats bsmf4:8,q4_K,nvfp4` sets BSMF4 with blocks of 8 (4.5 bits per
weight) beside Q4_K (4.5) and NVFP4 (4.5).

The differences are those of the quantization of random weights, a measure of
the datapath and not of the quality of a trained model: attention runs in float
in every format (see llama_model.py), and the error grows with the layers.

Usage (after `pip install "multifloat[torch]"`):

    python3 examples/compare.py [--config llama-3.2-1b] [--device cuda:0]
                                [--layers N] [--length 128]
                                [--formats bsmf6:16,bsmf6:8,mf6u:32]
                                [--acts 16,8]
                                [--llama-bin build/bin [--llama-device cuda]]

or from the repository root, after a build of the library:

    MF_LIBRARY=build/release/libmf.so PYTHONPATH=python \
        python3 examples/compare.py --layers 2
"""
import argparse

import torch

import mf
from llama_model import (
    CONFIGS,
    Config,
    Track,
    activation_widths,
    add_format_arguments,
    block,
    logits_of,
    make_format,
    open_ggml,
)

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="llama-3.2-1b", choices=CONFIGS)
parser.add_argument("--device", default="cuda" if mf.has_cuda() else "cpu")
parser.add_argument("--layers", type=int, help="fewer layers than the config")
parser.add_argument("--length", type=int, default=128, help="tokens")
add_format_arguments(parser, "bsmf6:16,bsmf6:8,mf6u:32", "16,8")
args = parser.parse_args()

cfg = Config(args.config, args.layers)
device = torch.device(args.device)
ggml = open_ggml(args, device)
formats = [
    make_format(s, device, ggml, args.length) for s in args.formats.split(",")
]
print(
    f"{cfg.name}: {cfg.layers} layers, dim {cfg.dim}, {cfg.heads} heads "
    f"({cfg.kv_heads} key/value), {args.length} tokens, {device}"
)

table = cfg.embedding_table()
torch.manual_seed(0)
tokens = torch.randint(0, cfg.vocab, (1, args.length))
x_float = table[tokens].to(device)
cos, sin = cfg.rope_tables(args.length, device)
widths = activation_widths(args)
tracks = {
    fmt: [
        Track(cfg, fmt, acts, x_float, args.length)
        for acts in (widths if fmt.native else [0])
    ]
    for fmt in formats
}


def gap(a):
    a = a.float().to(x_float.device)
    return ((x_float - a).norm() / x_float.norm()).item()


for i in range(cfg.layers):
    host = cfg.layer_weights(i)
    weights = {n: m.to(device) for n, m in host.items()}
    x_float = block(cfg, x_float, weights, cos, sin, False)
    del weights
    parts = []
    for fmt in formats:
        w = fmt.layer(host)
        fmt.warm(w)
        for track in tracks[fmt]:
            track.layer(w)
            parts.append(f"{track.label.split(' (')[0]} {gap(track.x):.2%}")
        del w
    print(
        f"layer {i + 1:2d}/{cfg.layers}: hidden state differs from float by "
        + ", ".join(parts),
        flush=True,
    )

head_float = cfg.head_weights(table)
reference = logits_of(cfg, x_float, head_float.to(device))
del head_float
for fmt in formats:
    head = fmt.quantize(cfg.head_weights(table))
    fmt.warm({"head": head})
    for track in tracks[fmt]:
        track.finish(head)
    del head

print()
print(
    f"{'format':34s} {'bits/weight':>11s} {'quantize s':>10s} "
    f"{'products s':>10s} {'forward s':>9s} {'hidden':>8s} "
    f"{'logits':>8s} {'token':>7s}"
)
for fmt in formats:
    for track in tracks[fmt]:
        logits = track.logits.to(device)
        logit_gap = ((reference - logits).norm() / reference.norm()).item()
        same = (logits.argmax(-1) == reference.argmax(-1)).float().mean()
        print(
            f"{track.label:34s} {fmt.bits():11.2f} {fmt.seconds:10.1f} "
            f"{track.products:10.2f} {track.seconds:9.2f} "
            f"{gap(track.x):8.2%} {logit_gap:8.2%} {same.item():7.1%}"
        )
