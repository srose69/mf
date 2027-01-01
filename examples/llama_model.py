# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The model of forward.py, compare.py and bench.py: a decoder of the Llama
architecture on random weights, the formats that its weights can take, and the
quantizers and kernels of llama.cpp to set beside those of MF.

The configurations are those of Llama 3.2 1B/3B and Llama 3.1 8B: grouped-query
attention, RoPE with the Llama 3 frequency scaling, RMSNorm, SwiGLU, 128256
tokens. The weights are random (normal, std 0.02, the initialization of the
reference implementation): a stand-in for a checkpoint, so what the examples
show is the datapath, its cost and what a format loses, not the quality of a
trained model.

A format is named by a string:

  bsmf<W>[:<block>]      BSMF weights of W bits (4, 6 or 8) with blocks of 8,
                         16 or 32 (default 16): bsmf4:8
  mf<W><u|q>[:<block>]   a general MF tensor (mf4u, mf6u, mf8u, mf16u, and the
                         profile Q ones), with a multiplier per block of that
                         many values, 0 for none (default): mf6u:32
  <ggml type>            a quant of llama.cpp (q4_K, q6_K, q8_0, nvfp4, ...);
                         it needs the build of llama.cpp (`--llama-bin`)

The products of the formats of MF are kernels of the library on the activations
of MF-A, 16 or 8 bits. MF8-A is what the inputs of the products are rounded to
through float, an explicit cast, since there is no conversion between the MF-A
widths yet. Attention is the exception for every format: MF has no product of
two activation tensors yet, so RoPE and `F.scaled_dot_product_attention` run in
float between two explicit casts (Q, K and V to float, the result back to
MF-A). The quants of llama.cpp run their own kernels in the backend of ggml,
which round the float activations to the type of the kernel themselves.
"""
import concurrent.futures
import ctypes
import glob
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

import mf
import mf.torch as mft

# dim, layers, heads, key/value heads, feed-forward width, vocabulary, RoPE
# base, Llama 3 RoPE scaling (factor, low, high, original length), tied head.
CONFIGS = {
    "llama-3.2-1b": dict(
        dim=2048, layers=16, heads=32, kv_heads=8, hidden=8192, vocab=128256,
        theta=500000.0, rope=(32.0, 1.0, 4.0, 8192), tied=True,
    ),
    "llama-3.2-3b": dict(
        dim=3072, layers=28, heads=24, kv_heads=8, hidden=8192, vocab=128256,
        theta=500000.0, rope=(32.0, 1.0, 4.0, 8192), tied=True,
    ),
    "llama-3.1-8b": dict(
        dim=4096, layers=32, heads=32, kv_heads=8, hidden=14336, vocab=128256,
        theta=500000.0, rope=(8.0, 1.0, 4.0, 8192), tied=False,
    ),
}  # fmt: skip
EPS = 1e-5  # rms_norm_eps of every configuration
CPU = torch.device("cpu")


def sync(where):
    if where.type == "cuda":
        torch.cuda.synchronize(where)


def draw(seed, *shape):
    """Reproducible weights, drawn on the CPU: the same on any device."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * 0.02


class Config:
    """The shape of the model and its random weights."""

    def __init__(self, name, layers=None):
        c = CONFIGS[name]
        self.name = name
        self.layers = layers or c["layers"]
        self.dim, self.heads, self.kv_heads = (
            c["dim"],
            c["heads"],
            c["kv_heads"],
        )
        self.hidden, self.vocab, self.tied = c["hidden"], c["vocab"], c["tied"]
        self.theta, self.rope = c["theta"], c["rope"]
        self.head_dim = self.dim // self.heads

    def shapes(self):
        """The matrices of a layer: rows x columns of each."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        return {
            "q": (q, self.dim),
            "k": (kv, self.dim),
            "v": (kv, self.dim),
            "o": (self.dim, q),
            "gate": (self.hidden, self.dim),
            "up": (self.hidden, self.dim),
            "down": (self.dim, self.hidden),
        }

    def layer_weights(self, i):
        return {
            n: draw(1000 * i + j, *s)
            for j, (n, s) in enumerate(self.shapes().items())
        }

    def embedding_table(self):
        return draw(10**6, self.vocab, self.dim)

    def head_weights(self, table):
        return table if self.tied else draw(10**6 + 1, self.vocab, self.dim)

    def rope_tables(self, length, device):
        """cos and sin of the rotation angles (Llama 3 frequency scaling)."""
        factor, low, high, original = self.rope
        step = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        inverse = 1.0 / self.theta ** (step / self.head_dim)
        wavelength = 2 * math.pi / inverse
        scaled = torch.where(
            wavelength > original / low, inverse / factor, inverse
        )
        smooth = (original / wavelength - low) / (high - low)
        middle = (1 - smooth) * inverse / factor + smooth * inverse
        inside = (wavelength >= original / high) & (
            wavelength <= original / low
        )
        inverse = torch.where(inside, middle, scaled)
        angles = torch.arange(length, dtype=torch.float32)[:, None] * inverse
        angles = torch.cat((angles, angles), -1)
        return angles.cos().to(device), angles.sin().to(device)


def rope(t, cos, sin):
    a, b = t.chunk(2, -1)
    rotated = torch.cat((-b, a), -1)
    return t * cos[None, :, None, :] + rotated * sin[None, :, None, :]


def block(cfg, x, w, cos, sin, native, act=None, width=16, linear=F.linear):
    """One layer, on weights of MF and MF-A activations of `width` bits or on
    float. `act` rounds the input of every product (MF8-A); without it the
    inputs keep the format they have. `linear(x, w)` is the product."""
    act = act or (lambda t: t)
    heads, kv, hd = cfg.heads, cfg.kv_heads, cfg.head_dim
    batch, length, _ = x.shape
    h = act(F.rms_norm(x, (cfg.dim,), eps=EPS))
    # Attention: the casts out and back are explicit, see the docstring.
    q, k, v = (linear(h, w[n]).float() for n in "qkv")
    q = rope(q.reshape(batch, length, heads, hd), cos, sin)
    k = rope(k.reshape(batch, length, kv, hd), cos, sin)
    v = v.reshape(batch, length, kv, hd)
    k, v = (t.repeat_interleave(heads // kv, dim=2) for t in (k, v))
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).reshape(batch, length, cfg.dim)
    a = mft.Acts.from_float(a, width=width) if native else act(a)
    x = x + linear(a, w["o"])
    # Feed-forward: MF-A from the norm to the residual sum.
    h = act(F.rms_norm(x, (cfg.dim,), eps=EPS))
    gate, up = linear(h, w["gate"]), linear(h, w["up"])
    z = mft.swiglu(gate, up) if native else F.silu(gate) * up
    return x + linear(act(z), w["down"])


def logits_of(cfg, x, head, act=None, linear=F.linear):
    h = F.rms_norm(x, (cfg.dim,), eps=EPS)
    return linear(act(h) if act else h, head).float()


class Format:
    """A format of the weights: quantizes a matrix, and keeps the bytes and the
    seconds spent. `device` is where its products run; `native` is true for the
    formats of MF, whose activations are MF-A and whose products are kernels of
    the library."""

    native = True

    def __init__(self, label, device):
        self.label, self.device = label, device
        self.seconds, self.bytes, self.count = 0.0, 0, 0

    def quantize(self, w):
        start = time.time()
        out, size = self.convert(w)
        self.seconds += time.time() - start
        self.bytes += size
        self.count += w.numel()
        return out

    def layer(self, host):
        return {n: self.quantize(m) for n, m in host.items()}

    def warm(self, weights):
        """One row through every matrix, so that the copies of the weights on
        the device and the kernels are ready before the timing."""
        for w in weights.values():
            probe = torch.full((1, w.shape[1]), 0.5, device=self.device)
            F.linear(mft.Acts.from_float(probe, width=16), w)
        sync(self.device)

    def bits(self):
        return 8 * self.bytes / self.count


class BsmfFormat(Format):
    def __init__(self, width, block, device):
        super().__init__(f"BSMF{width} b{block}", device)
        self.width, self.block = width, block

    def convert(self, w):
        out = mft.Weights.from_float(
            w, width=self.width, block=self.block, device=self.device
        )
        return out, out.data_bytes.numel()


class TensorFormat(Format):
    """A general MF tensor, `mf.Tensor`: with blocks it runs on the CPU."""

    def __init__(self, name, block, device):
        super().__init__(f"{name} b{block}", CPU if block else device)
        self.name, self.block = name, block
        # the element, and a multiplier of 16 bits for every block
        self.per_weight = int(name[2:-1]) + (16 / block if block else 0)

    def convert(self, w):
        out = mf.Tensor.from_values(w, self.name, block=self.block)
        return out, round(w.numel() * self.per_weight / 8)


class GgmlFormat(Format):
    """A quant of llama.cpp: the matrices are quantized by ggml and the
    products are run by its backend (CUDA or CPU) on `tokens` rows of float
    activations."""

    native = False

    def __init__(self, ggml, name, tokens, device):
        super().__init__(name, device)
        self.ggml, self.kind, self.tokens = ggml, ggml.find(name), tokens

    def quantize(self, w):
        matrix, seconds = self.ggml.matrix(self.kind, w, self.tokens)
        self.seconds += seconds  # the quantization alone
        self.bytes += matrix.size
        self.count += w.numel()
        return matrix

    def warm(self, weights):
        for w in weights.values():
            w(torch.zeros(self.tokens, w.cols))


def make_format(spec, device, ggml=None, tokens=0):
    """The format named by `spec` (see the top of this file). `ggml` is the
    llama.cpp to take a quant from, and `tokens` the rows of its activations."""
    name, _, option = spec.partition(":")
    lower = name.lower()
    if re.fullmatch(r"bsmf[468]", lower):
        block = int(option or 16)
        if block not in (8, 16, 32):
            raise SystemExit(f"{spec}: the block of BSMF is 8, 16 or 32")
        return BsmfFormat(int(lower[4:]), block, device)
    if re.fullmatch(r"mf(4|6|8|16)[qu]", lower):
        block = int(option or 0)
        if block < 0 or block % 8:
            raise SystemExit(f"{spec}: the block is 0 or a multiple of 8")
        return TensorFormat(lower, block, device)
    if re.match(r"(bsmf|mf)\d", lower):
        raise SystemExit(
            f"{spec}: the formats of MF are bsmf4, bsmf6, bsmf8 and "
            "mf4u, mf6u, mf8u, mf16u (or q)"
        )
    if ggml is None:
        raise SystemExit(f"{spec}: a quant of llama.cpp needs --llama-bin")
    return GgmlFormat(ggml, name, tokens, ggml.device)


def add_format_arguments(parser, default_formats, default_acts):
    parser.add_argument(
        "--formats",
        default=default_formats,
        help="the formats of the weights, for example "
        "bsmf4:8,mf6u:32,q4_K (see examples/llama_model.py)",
    )
    parser.add_argument(
        "--acts",
        default=default_acts,
        help="the MF-A widths of the activations of the formats of MF, for "
        "example 16 or 16,8",
    )
    parser.add_argument(
        "--llama-bin", help="a llama.cpp binary, or its directory"
    )
    parser.add_argument(
        "--llama-device",
        help="the backend of ggml, cuda or cpu (default: that of --device)",
    )


def open_ggml(args, device):
    """The llama.cpp of the arguments, or None."""
    if not args.llama_bin:
        return None
    return Ggml(args.llama_bin, torch.device(args.llama_device or device))


def activation_widths(args):
    try:
        widths = [int(a) for a in args.acts.split(",")]
    except ValueError:
        widths = []
    if not widths or any(a not in (8, 16) for a in widths):
        raise SystemExit("--acts: the widths 8 and 16, for example 16,8")
    return widths


class Ggml:
    """llama.cpp: the ggml library that sits beside a binary of its build. Its
    quantizers are those of `llama-quantize` (the rows split between threads, no
    importance matrix); a product of a quantized matrix and float activations
    runs in its backend, CUDA or CPU, with the kernels of llama.cpp, which round
    the activations themselves (to Q8_K, Q8_0 or Q8_1, by the type)."""

    class Params(ctypes.Structure):
        # struct ggml_init_params of ggml.h
        _fields_ = [
            ("mem_size", ctypes.c_size_t),
            ("mem_buffer", ctypes.c_void_p),
            ("no_alloc", ctypes.c_bool),
        ]

    # The scale of a tensor of a type that needs one (ggml_needs_scale: NVFP4):
    # the weights are divided by it so that the largest scale of a block of
    # 16 is the largest of an E4M3 (6 for the element, 448 for the scale).
    SCALE_RANGE = 6 * 448

    def __init__(self, path, where):
        directory = path if os.path.isdir(path) else os.path.dirname(path)
        found = sorted(glob.glob(os.path.join(directory, "libggml-base.so*")))
        if not found:
            raise SystemExit(f"no libggml-base.so beside {path}")
        c, P, I64 = ctypes, ctypes.c_void_p, ctypes.c_int64
        mode = c.RTLD_GLOBAL
        self.device = where
        self.base = base = c.CDLL(found[0], mode=mode)

        def sig(lib, name, res, *types):
            getattr(lib, name).restype = res
            getattr(lib, name).argtypes = list(types)

        base.ggml_type_name.restype = c.c_char_p
        sig(base, "ggml_needs_scale", c.c_bool, c.c_int)
        sig(base, "ggml_blck_size", I64, c.c_int)
        sig(base, "ggml_row_size", c.c_size_t, c.c_int, I64)
        sig(base, "ggml_quantize_init", None, c.c_int)
        sig(
            base,
            "ggml_quantize_chunk",
            c.c_size_t,
            c.c_int,
            P,
            P,
            I64,
            I64,
            I64,
            P,
        )
        sig(base, "ggml_init", P, self.Params)
        sig(base, "ggml_free", None, P)
        sig(base, "ggml_new_tensor_1d", P, P, c.c_int, I64)
        sig(base, "ggml_new_tensor_2d", P, P, c.c_int, I64, I64)
        sig(base, "ggml_mul_mat", P, P, P, P)
        sig(base, "ggml_mul_mat_ext", P, P, P, P, P, P)
        sig(base, "ggml_new_graph_custom", P, P, c.c_size_t, c.c_bool)
        sig(base, "ggml_build_forward_expand", None, P, P)
        sig(base, "ggml_backend_alloc_ctx_tensors", P, P, P)
        sig(base, "ggml_backend_buffer_free", None, P)
        sig(base, "ggml_backend_tensor_set", None, P, P, c.c_size_t, c.c_size_t)
        sig(base, "ggml_backend_tensor_get", None, P, P, c.c_size_t, c.c_size_t)
        sig(base, "ggml_backend_graph_compute", c.c_int, P, P)
        sig(base, "ggml_backend_synchronize", None, P)
        if where.type == "cuda":
            cuda = c.CDLL(os.path.join(directory, "libggml-cuda.so"), mode=mode)
            sig(cuda, "ggml_backend_cuda_init", P, c.c_int)
            self.backend = cuda.ggml_backend_cuda_init(where.index or 0)
        else:
            cpu = c.CDLL(os.path.join(directory, "libggml-cpu.so"), mode=mode)
            sig(cpu, "ggml_backend_cpu_init", P)
            sig(cpu, "ggml_backend_cpu_set_n_threads", None, P, c.c_int)
            self.backend = cpu.ggml_backend_cpu_init()
            cpu.ggml_backend_cpu_set_n_threads(self.backend, os.cpu_count())
        if not self.backend:
            raise SystemExit(f"ggml has no backend for {where}")
        self.threads = os.cpu_count()
        self.pool = concurrent.futures.ThreadPoolExecutor(self.threads)

    def find(self, name):
        """The ggml type `name` (q4_K, nvfp4, ...): its id and whether it
        needs the scale of the tensor."""
        for t in range(64):
            got = self.base.ggml_type_name(t)
            if got is not None and got.lower() == name.lower().encode():
                self.base.ggml_quantize_init(t)
                return t, self.base.ggml_needs_scale(t)
        raise SystemExit(f"this ggml has no type {name}")

    def quantize(self, kind, w):
        """The matrix `w` (rows x cols, float32, CPU) quantized: its bytes, the
        scale of the tensor (None if the type has none) and the seconds."""
        t, needs_scale = kind
        rows, cols = w.shape
        block = self.base.ggml_blck_size(t)
        if cols % block:
            raise SystemExit(f"{cols} columns are not a multiple of {block}")
        scale = None
        if needs_scale:
            scale = float(w.abs().max()) / self.SCALE_RANGE
            w = w / scale
        src = np.ascontiguousarray(w.numpy(), dtype=np.float32)
        quantized = np.zeros(rows * self.base.ggml_row_size(t, cols), np.uint8)
        per = -(-rows // self.threads)

        def quantize(first):
            last = min(rows, first + per)
            self.base.ggml_quantize_chunk(
                t,
                src.ctypes.data,
                quantized.ctypes.data,
                first * cols,
                last - first,
                cols,
                None,
            )

        start = time.time()
        list(self.pool.map(quantize, range(0, rows, per)))
        return quantized, scale, time.time() - start

    def matrix(self, kind, w, tokens):
        """The matrix `w` quantized and resident in the backend, with the graph
        of its product with `tokens` rows of activations, and the seconds of the
        quantization."""
        quantized, scale, seconds = self.quantize(kind, w)
        products = Products(
            self, kind[0], [(quantized, scale)], *w.shape, tokens
        )
        return products, seconds

    def matrices(self, kind, ws, tokens):
        """Several matrices of one shape: the graph of all their products with
        the same activations, and the seconds of the quantization."""
        parts = [self.quantize(kind, w) for w in ws]
        products = Products(
            self, kind[0], [(q, s) for q, s, _ in parts], *ws[0].shape, tokens
        )
        return products, sum(t for _, _, t in parts)


class Products:
    """Quantized matrices of one type in the backend of ggml, and the graph of
    their products with `tokens` rows of float activations: one graph, as the
    layers of a model are, so that a run is launches of kernels without the host
    between them."""

    def __init__(self, ggml, t, matrices, rows, cols, tokens):
        b = self.base = ggml.base
        self.ggml, self.rows, self.cols, self.tokens = ggml, rows, cols, tokens
        self.size, self.seconds = sum(q.size for q, _ in matrices), 0.0
        n = len(matrices)
        self.ctx = b.ggml_init(
            Ggml.Params((1 << 20) + (1 << 16) * n, None, True)
        )
        self.x = b.ggml_new_tensor_2d(self.ctx, 0, cols, tokens)
        self.graph = b.ggml_new_graph_custom(self.ctx, 2 * n + 8, False)
        weights, scales, self.y = [], [], []
        for _, scale in matrices:
            w = b.ggml_new_tensor_2d(self.ctx, t, cols, rows)
            if scale is None:
                s, y = None, b.ggml_mul_mat(self.ctx, w, self.x)
            else:
                s = b.ggml_new_tensor_1d(self.ctx, 0, 1)
                y = b.ggml_mul_mat_ext(self.ctx, w, self.x, s, None)
            b.ggml_build_forward_expand(self.graph, y)
            weights.append(w)
            scales.append(s)
            self.y.append(y)
        self.buffer = b.ggml_backend_alloc_ctx_tensors(self.ctx, ggml.backend)
        for w, s, (quantized, scale) in zip(weights, scales, matrices):
            b.ggml_backend_tensor_set(
                w, quantized.ctypes.data, 0, quantized.size
            )
            if s is not None:
                value = np.array([scale], np.float32)
                b.ggml_backend_tensor_set(s, value.ctypes.data, 0, 4)

    def set_input(self, rows):
        """Uploads the activations: a float32 array of tokens x cols."""
        rows = np.ascontiguousarray(rows, dtype=np.float32)
        self.base.ggml_backend_tensor_set(
            self.x, rows.ctypes.data, 0, rows.nbytes
        )

    def compute(self):
        """Runs the graph and waits; returns the seconds of the kernels."""
        b = self.base
        start = time.perf_counter()
        status = b.ggml_backend_graph_compute(self.ggml.backend, self.graph)
        b.ggml_backend_synchronize(self.ggml.backend)
        seconds = time.perf_counter() - start
        if status != 0:
            raise SystemExit(f"ggml: the product failed with status {status}")
        return seconds

    def __call__(self, x):
        """The product of the activations `x` (tokens x cols, float) with the
        first matrix, float32 on the device of `x`; `seconds` is the time of
        the kernels alone."""
        rows = x.detach().float().cpu().numpy().reshape(-1, self.cols)
        out = np.empty((rows.shape[0], self.rows), np.float32)
        self.set_input(rows)
        self.seconds = self.compute()
        self.base.ggml_backend_tensor_get(
            self.y[0], out.ctypes.data, 0, out.nbytes
        )
        shape = tuple(x.shape[:-1]) + (self.rows,)
        return torch.from_numpy(out).reshape(shape).to(x.device)

    def __del__(self):
        if getattr(self, "buffer", None):
            self.base.ggml_backend_buffer_free(self.buffer)
            self.base.ggml_free(self.ctx)
            self.buffer = None


class Track:
    """A format of the weights run through the layers: with MF-A activations of
    `acts` bits for the formats of MF, with those of ggml for llama.cpp."""

    def __init__(self, cfg, fmt, acts, x_float, length):
        self.cfg, self.fmt, self.acts = cfg, fmt, acts
        self.seconds = self.products = 0.0
        self.device = fmt.device
        self.cos, self.sin = cfg.rope_tables(length, self.device)
        self.label = (
            f"{fmt.label} + A{acts} (MF)"
            if fmt.native
            else f"{fmt.label} (llama.cpp)"
        )
        x = x_float.to(self.device)
        self.x = mft.Acts.from_float(x, width=acts) if fmt.native else x
        self.logits = None

    def act(self, t):
        """The input of a product: MF16-A as it is, MF8-A rounded to 8 bits
        through float (an explicit cast); ggml rounds its own inputs."""
        if not self.fmt.native or self.acts == 16:
            return t
        return mft.Acts.from_float(t.float(), width=8)

    def linear(self, x, w):
        """The product, and the time of its kernels."""
        if not self.fmt.native:
            y = w(x)
            self.products += w.seconds
            return y
        sync(self.device)
        start = time.time()
        y = F.linear(x, w)
        sync(self.device)
        self.products += time.time() - start
        return y

    def layer(self, w):
        sync(self.device)
        start = time.time()
        self.x = block(
            self.cfg,
            self.x,
            w,
            self.cos,
            self.sin,
            self.fmt.native,
            self.act,
            self.acts,
            self.linear,
        )
        sync(self.device)
        self.seconds += time.time() - start

    def finish(self, head):
        sync(self.device)
        start = time.time()
        self.logits = logits_of(self.cfg, self.x, head, self.act, self.linear)
        sync(self.device)
        self.seconds += time.time() - start
