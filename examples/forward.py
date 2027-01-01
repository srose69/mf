# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Prefill of a Llama-architecture model on the kernels of MF.

The configuration is that of Llama 3.2 1B, 3.2 3B or 3.1 8B (`--config`), the
weights are random (see llama_model.py). Per layer: RMSNorm, Q/K/V projections,
RoPE, causal attention over grouped keys and values, output projection and
residual, RMSNorm, gate/up projections, fused SwiGLU, down projection and
residual. The weights are in one format (`--format`, for example bsmf6:16 or
mf8u:0) and the activations are MF-A of 16 or 8 bits (`--acts`): the norms,
products, SwiGLU and residual sums are integer kernels of the library, on the
CUDA device when there is one. Attention runs in float between two explicit
casts, because MF has no product of two activation tensors yet.

The weights are quantized layer by layer, on the host, so that a model larger
than the memory of the device can run; the time printed is that of the layers
and the head, without the quantization. compare.py sets several formats beside
each other and the float model, bench.py measures the speed of the products.

Usage (after `pip install "multifloat[torch]"`):

    python3 examples/forward.py [--config llama-3.2-1b] [--device cuda:0]
                                [--layers N] [--length 128]
                                [--format bsmf6:16] [--acts 16]

or from the repository root, after a build of the library:

    MF_LIBRARY=build/release/libmf.so PYTHONPATH=python \
        python3 examples/forward.py --layers 2
"""
import argparse

import torch

import mf
from llama_model import CONFIGS, Config, Track, make_format

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="llama-3.2-1b", choices=CONFIGS)
parser.add_argument("--device", default="cuda" if mf.has_cuda() else "cpu")
parser.add_argument("--layers", type=int, help="fewer layers than the config")
parser.add_argument("--length", type=int, default=128, help="tokens")
parser.add_argument(
    "--format",
    default="bsmf6:16",
    help="the format of the weights: bsmf<W>[:<block>] or mf<W><u|q>[:<block>]",
)
parser.add_argument("--acts", type=int, default=16, choices=(8, 16))
args = parser.parse_args()

cfg = Config(args.config, args.layers)
device = torch.device(args.device)
fmt = make_format(args.format, device)
print(
    f"{cfg.name}: {cfg.layers} layers, dim {cfg.dim}, {cfg.heads} heads "
    f"({cfg.kv_heads} key/value), {fmt.label} + MF{args.acts}-A, "
    f"{args.length} tokens, {device}"
)

table = cfg.embedding_table()
torch.manual_seed(0)
tokens = torch.randint(0, cfg.vocab, (1, args.length))
track = Track(cfg, fmt, args.acts, table[tokens], args.length)
for i in range(cfg.layers):
    weights = fmt.layer(cfg.layer_weights(i))
    fmt.warm(weights)
    track.layer(weights)
    print(f"layer {i + 1:2d}/{cfg.layers}", flush=True)
head = fmt.quantize(cfg.head_weights(table))
fmt.warm({"head": head})
track.finish(head)

logits = track.logits
print(
    f"weights: {fmt.bytes / 2**20:.0f} MiB, {fmt.bits():.2f} bits each, "
    f"quantized in {fmt.seconds:.1f} s"
)
print(
    f"forward: {track.seconds:.2f} s ({track.products:.2f} s in the products); "
    f"logits {tuple(logits.shape)}"
)
print(f"next token after the last position: {logits[0, -1].argmax().item()}")
