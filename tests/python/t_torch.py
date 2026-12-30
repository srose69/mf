# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""mf.torch: Acts and Weights as tensor types. The encoders against the host
encoders (mf.Acts), F.linear against the product of the package (mf.gemm) and
the output of a layer as the input of the next one (a chain), on the CPU and on
CUDA with the same bits; casts, views, select, slice and cat; the operations
that have no native MF are refused; the layer with float tensors and its
gradients; state_dict with the calibration; the current CUDA device is left as
it was.
Usage: MF_LIBRARY=<build>/libmf.so PYTHONPATH=python
python3 tests/python/t_torch.py
(ctest: python_t_torch)"""
import copy
import struct
import sys

import torch

import mf
import mf.torch as mft

F = torch.nn.functional
fails = cases = 0


def check(ok, msg):
    global fails, cases
    cases += 1
    if not ok:
        fails += 1
        print("FAIL", msg, flush=True)


def host_acts(y):
    """The mf.Acts of an Acts tensor (the bytes of the tensor with a header)."""
    rows, cols = y.codes.shape[0], y.shape[-1]
    head = b"MFAC" + bytes([y.width, 1]) + struct.pack("<hII", y.kx, rows, cols)
    body = y.codes.cpu().numpy().tobytes() + y.scales.cpu().numpy().tobytes()
    return mf.Acts.from_bytes(head + body)


def same_bits(a, b):
    return torch.equal(a.cpu(), b.cpu())


def refuses(f):
    try:
        f()
    except NotImplementedError:
        return True
    return False


torch.manual_seed(0)
devices = ["cpu"] + (
    ["cuda"] if mf.has_cuda() and torch.cuda.is_available() else []
)
M, K, N = 96, 128, 7
W, W2 = torch.randn(M, K), torch.randn(64, M) * 0.2
X = torch.randn(N, K) * torch.exp(torch.randn(N, 1))
results = {}
for width_w, block in ((4, 8), (6, 16), (8, 32)):
    for act in (8, 16):
        for dev in devices:
            w = mft.Weights.from_float(W, width_w, block, dev)
            w2 = mft.Weights.from_float(W2, width_w, block, dev)
            x = mft.Acts.from_float(X.to(dev), act)
            tag = f"BSMF{width_w} b{block} MF{act}-A on {dev}"
            host = mf.Acts.encode(X, width=act)
            check(
                x.kx == host.kx and host_acts(x).to_bytes() == host.to_bytes(),
                f"{tag}: the encoder differs from mf.Acts.encode",
            )
            y = F.linear(x, w)
            check(
                isinstance(y, mft.Acts)
                and y.width == 16
                and y.shape == (N, M)
                and y.device.type == dev,
                f"{tag}: the output is not MF16-A on {dev}",
            )
            hw = mf.Weights.encode(W, width_w, block)
            want = mf.gemm(hw, host)
            check(
                same_bits(y.to(torch.float32), torch.from_numpy(want.values)),
                f"{tag}: F.linear differs from mf.gemm",
            )
            z = F.linear(y, w2)  # the chain: y as it is
            want2 = mf.gemm(mf.Weights.encode(W2, width_w, block), host_acts(y))
            check(
                same_bits(z.to(torch.float32), torch.from_numpy(want2.values)),
                f"{tag}: the chain differs from mf.gemm",
            )
            results.setdefault(tag.rsplit(" on ", 1)[0], []).append(
                z.to(torch.float32).cpu()
            )
for tag, outs in results.items():
    check(
        all(torch.equal(outs[0], o) for o in outs), f"{tag}: the devices differ"
    )

# casts, views, select, slice, cat, the sum and the product, refusals
results_ops = []
for dev in devices:
    x = mft.Acts.from_float(X.to(dev), 16)
    check(
        torch.equal(
            x.to(torch.float32).cpu(), torch.from_numpy(host_acts(x).decode())
        ),
        f"cast to float32 on {dev}",
    )
    check(
        x.to(torch.bfloat16).dtype == torch.bfloat16
        and x.to(torch.float16).dtype == torch.float16,
        f"cast to 16-bit types on {dev}",
    )
    check(
        abs(float((x.float() - X.to(dev)).abs().max())) < 1e-3,
        f"MF16-A values on {dev}",
    )
    check(
        x.view(1, N, K).shape == (1, N, K)
        and x.reshape(-1, K).shape == (N, K)
        and x.clone().kx == x.kx
        and x.detach().shape == x.shape,
        f"views on {dev}",
    )
    check(
        torch.equal(x[3].float().cpu(), x.float().cpu()[3])
        and x[3].shape == (K,),
        f"select on {dev}",
    )
    check(
        torch.equal(x[2:5].float().cpu(), x.float().cpu()[2:5]),
        f"slice on {dev}",
    )
    for start in (None, -100, -2, 0, 3, N, N + 10):
        for stop in (None, -100, -1, 0, 1, N, N + 10):
            s = slice(start, stop)
            got, want = x[s], x.float()[s]
            check(
                got.shape == want.shape and torch.equal(got.float(), want),
                f"slice {s} on {dev}",
            )
    for i in (-N - 1, N):
        try:
            x[i]
            check(False, f"out of range select {i} on {dev}")
        except IndexError:
            check(True, "")
    try:
        x[3:1].to(torch.float64)
        check(False, f"unsupported cast of an empty slice on {dev}")
    except TypeError:
        check(True, "")
    check(
        torch.equal(torch.cat([x[:3], x[3:]]).float().cpu(), x.float().cpu()),
        f"cat on {dev}",
    )
    check(x.to("cpu").device.type == "cpu", f"to(device) on {dev}")
    check(
        refuses(lambda: x.sum())
        and refuses(lambda: x * 2)
        and refuses(lambda: x - x),
        f"an operation without a native MF ran on {dev}",
    )
    other = mft.Acts.from_float((X * 0.3).flip(0).to(dev), 8)
    s, p = x + other, x * other
    check(
        isinstance(s, mft.Acts)
        and isinstance(p, mft.Acts)
        and s.width == 16
        and s.shape == x.shape,
        f"x + y and x * y give MF16-A on {dev}",
    )
    check(
        torch.equal(s.float().cpu(), mft.add(x, other).float().cpu()),
        f"x + y is mf.ops.add on {dev}",
    )
    xf, of = x.float().cpu(), other.float().cpu()
    check(
        float(
            (
                (s.float().cpu() - (xf + of)).abs() / (xf + of).abs().amax()
            ).amax()
        )
        < 1e-4
        and float(
            ((p.float().cpu() - xf * of).abs() / (xf * of).abs().amax()).amax()
        )
        < 1e-4,
        f"the sum and the product against the float ones on {dev}",
    )
    results_ops.append((s.float().cpu(), p.float().cpu()))
    w = mft.Weights.from_float(W, 4, 16, dev)
    check(
        torch.equal(
            w.to(torch.float32).cpu(),
            torch.from_numpy(mf.Weights.encode(W, 4, 16).decode()),
        ),
        f"the cast of the weights on {dev}",
    )
    check(refuses(lambda: w + 1) and w.shape == (M, K), f"weights on {dev}")

check(
    all(
        torch.equal(results_ops[0][0], r[0])
        and torch.equal(results_ops[0][1], r[1])
        for r in results_ops
    ),
    "the sum and the product differ between the devices",
)

# the layer: Acts in and out, floats in and out, gradients, state_dict,
# calibration
model = torch.nn.Sequential(
    torch.nn.Linear(K, 64, bias=False),
    torch.nn.Linear(64, 32, bias=False),
    torch.nn.Linear(30, 7),
)
for dev in devices:
    q = mft.convert(copy.deepcopy(model), width=4, block=8)
    check(
        isinstance(q[0], mft.Linear)
        and isinstance(q[1], mft.Linear)
        and not isinstance(q[2], mft.Linear),
        "convert: in_features 30 must stay a float layer",
    )
    q = q.to(dev)
    x = X.to(dev)
    xa = mft.Acts.from_float(x, 16)
    ya = q[1](q[0](xa))  # MF all the way
    yf = q[1](q[0](x))  # floats at the edges of every layer
    check(
        isinstance(ya, mft.Acts) and ya.shape == (N, 32),
        f"Acts through two layers on {dev}",
    )
    check(
        torch.allclose(ya.float(), yf, atol=0.05, rtol=0.05),
        f"float and Acts paths agree on {dev}",
    )
    # gradients: dX = dY W (the cast of the weights)
    xg = x.clone().requires_grad_(True)
    out = q[0](xg)
    g = torch.randn_like(out)
    out.backward(g)
    check(
        xg.grad is not None
        and torch.allclose(
            xg.grad, g @ q[0].weight.to(torch.float32), atol=1e-5
        ),
        f"the gradient of the input on {dev}",
    )
    # calibration: a row is the same alone and among others, and survives
    # state_dict
    layer = q[0].calibrate(x)
    alone = layer(x[3:4])
    mixed = layer(torch.cat([x[3:4], 100 * torch.randn(4, K, device=dev)]))[:1]
    check(
        torch.equal(alone, mixed)
        and layer.kx is not None
        and layer.ko is not None,
        f"calibrated: a row differs between batches on {dev}",
    )
    other = mft.Linear.from_linear(model[0], 4, 8).to(dev)
    other.load_state_dict(layer.state_dict())
    check(
        torch.equal(other(x), layer(x))
        and other.kx == layer.kx
        and other.ko == layer.ko,
        f"load_state_dict on {dev}",
    )
    check(
        layer.state_dict()["bsmf"].dtype == torch.uint8,
        "the BSMF bytes in state_dict",
    )
    for assign in (False, True):
        old = mft.Linear.from_linear(model[0], 4, 8).to(dev)
        replacement = copy.deepcopy(model[0]).to(dev)
        with torch.no_grad():
            replacement.weight.mul_(-2)
        new = mft.Linear.from_linear(replacement, 4, 8)
        before = old(x)
        old.load_state_dict(new.state_dict(), assign=assign)
        check(
            torch.equal(old(x), new(x)) and not torch.equal(old(x), before),
            f"load_state_dict assign={assign} invalidates weights on {dev}",
        )
    with torch.inference_mode():
        inferred = mft.Linear.from_linear(model[0], 4, 8).to(dev)
        expected = inferred(x)
        inferred.bsmf.copy_(new.bsmf)
        check(
            torch.equal(inferred(x), new(x))
            and not torch.equal(inferred(x), expected),
            f"inference tensor weight updates on {dev}",
        )
    check(
        torch.equal(inferred(x), new(x)),
        f"layer created in inference_mode used outside it on {dev}",
    )

shared = torch.nn.Linear(K, 64, bias=False)
aliases = torch.nn.Module()
aliases.a = shared
aliases.b = shared
aliases.nested = torch.nn.Sequential(shared)
aliases = mft.convert(aliases)
check(
    isinstance(aliases.a, mft.Linear)
    and aliases.a is aliases.b
    and aliases.a is aliases.nested[0],
    "convert preserves shared layers",
)
check(
    refuses(
        lambda: mft.Linear.from_linear(torch.nn.Linear(K, 8, bias=True), 4, 8)(
            mft.Acts.from_float(X, 16)
        )
    ),
    "a bias on Acts has no native sum yet",
)

# a call on another CUDA device leaves the current device of PyTorch
if len(devices) > 1 and torch.cuda.device_count() > 1:
    torch.cuda.set_device(0)
    w = mft.Weights.from_float(W, 4, 16, "cuda:1")
    y = F.linear(mft.Acts.from_float(X.to("cuda:1"), 16), w)
    check(
        torch.cuda.current_device() == 0
        and y.device.index == 1
        and same_bits(
            y.to(torch.float32),
            torch.from_numpy(
                mf.gemm(
                    mf.Weights.encode(W, 4, 16), mf.Acts.encode(X, width=16)
                ).values
            ),
        ),
        "a call on cuda:1 moved the current device or changed the result",
    )
print(
    f"torch: {cases} checks, {'OK' if not fails else 'FAILED'} "
    f"({fails} failures)"
)
sys.exit(fails != 0)
