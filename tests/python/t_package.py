# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The Python package mf: tensors from NumPy arrays and lists, their bytes and
values against the reference in Python, the product on the CPU (fast and
reference kernels) and on a CUDA device against each other and against exact
Python integers, the decoded outputs against the codes, the output scale that
clips nothing, and the errors.
Usage: MF_LIBRARY=<build>/libmf.so PYTHONPATH=python
python3 tests/python/t_package.py   (ctest: python_t_package)
"""
import os, sys
import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"),
)
import mf
from bsmf_bytes import DWORD, decode, decode_int, encode

fails = cases = 0


def check(ok, msg):
    global fails, cases
    cases += 1
    if not ok:
        fails += 1
        print("FAIL", msg, flush=True)


rng = np.random.default_rng(3)
print(f"mf {mf.__version__}, CUDA {'yes' if mf.has_cuda() else 'no'}")
devices = ["cpu"] + (["cuda"] if mf.has_cuda() else [])
for width, block in ((4, 8), (4, 16), (6, 32), (8, 16), (8, 32)):
    M, N, K = 70, 5, 256
    W = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 1, (M, 1)))
    X = rng.standard_normal((N, K)) * 2
    w = mf.Weights.encode(W, width, block)
    check(
        w.to_bytes() == encode(W, block, width, DWORD),
        f"BSMF{width} b{block}: the bytes differ from the reference encoder",
    )
    check(
        (w.width, w.block, w.shape) == (width, block, (M, K))
        and 3 <= w.q <= 16,
        f"BSMF{width} b{block}: the header fields",
    )
    check(
        np.array_equal(w.decode(), decode(w.to_bytes()).astype(np.float32)),
        f"BSMF{width} b{block}: the values differ from the reference decoder",
    )
    check(
        mf.Weights.from_bytes(w.to_bytes()).to_bytes() == w.to_bytes(),
        "the bytes of the weights load back",
    )
    check(
        mf.Weights.encode(W.astype(np.float32), width, block).to_bytes()
        == encode(W.astype(np.float32).astype(np.float64), block, width, DWORD),
        "float32 input",
    )
    for xw in (8, 16):
        name = f"MF{xw}-A"
        x = mf.Acts.encode(X, width=xw)
        check(
            x.width == xw and x.shape == (N, K), "the activation header fields"
        )
        check(
            mf.Acts.from_bytes(x.to_bytes()).to_bytes() == x.to_bytes(),
            "the bytes of the activations load back",
        )
        for output in ("mf16a", "mf16"):
            ref = mf.gemm(w, x, output=output, reference=True, exact=True)
            # the exact results against Python integers over the decoded
            # lattice integers: the value of an activation is K mu 2^x
            # 2^(kx - 5) (MF8-A) or 2^(kx - 16) (MF16-A)
            L = decode_int(w.to_bytes())[0].astype(object)
            xv = x.decode().astype(np.float64)
            Kx = np.array(
                [
                    [
                        int(round(v * 2.0 ** ((16 if xw == 16 else 5) - x.kx)))
                        for v in row
                    ]
                    for row in xv
                ],
                dtype=object,
            )
            want = np.array(
                [
                    [int((L[i] * Kx[j]).sum()) for j in range(N)]
                    for i in range(M)
                ],
                dtype=object,
            )
            check(
                (ref.exact == want).all(),
                f"BSMF{width} b{block} {output} {name}: "
                "exact results differ from Python integers",
            )
            for dev in (
                devices if xw == 8 else ["cpu"]
            ):  # the CUDA kernels take MF8-A
                got = mf.gemm(w, x, output=output, device=dev, exact=True)
                same = (
                    np.array_equal(got.values, ref.values)
                    and np.array_equal(got.codes, ref.codes)
                    and (got.exact == ref.exact).all()
                    and got.ko == ref.ko
                )
                if output == "mf16a":
                    same = same and np.array_equal(got.scales, ref.scales)
                check(
                    same,
                    f"BSMF{width} b{block} {output} {name} on {dev}: "
                    "differs from the reference kernel",
                )
            # one rounding of the product of the decoded operands: MF16-A
            # keeps the relative precision of MF16 in every block, static MF16
            # has the step 2^(ko - 13) below the knee and twice that above it,
            # so no output is further than 2^(ko - 13) from the product
            yf = (
                w.decode().astype(np.float64) @ x.decode().astype(np.float64).T
            ).T
            if output == "mf16a":
                err = np.sum((yf - ref.values) ** 2) / np.sum(yf**2)
                check(
                    err < 1e-7,
                    f"BSMF{width} b{block} mf16a: the outputs are not the "
                    f"rounded product of the decoded operands ({err:.2e})",
                )
            else:
                err = np.abs(yf - ref.values).max() / 2.0 ** (ref.ko - 13)
                check(
                    err <= 1 + 1e-9,
                    f"BSMF{width} b{block} mf16: an output is {err:.3f} steps "
                    "from the product of the decoded operands",
                )
            top = (
                (ref.codes[:, :M] & 0x7FFF) == 0x7FFF
                if output == "mf16a"
                else (ref.codes & 0x7FFF) == 0x7FFF
            )
            check(
                not top.any(), f"{output}: suggest_ko lets an output saturate"
            )
# Native operations on mf.Acts, with mixed widths and no PyTorch import.
torch_was_loaded = "torch" in sys.modules
import mf.ops

check(("torch" in sys.modules) == torch_was_loaded, "mf.ops imports PyTorch")
ones = mf.Acts.encode(np.ones((2, 32)), width=8)
twos = mf.Acts.encode(np.full((2, 32), 2.0), width=16)
gain = mf.Acts.encode(np.ones((1, 32)), width=16)
for name, args, expected in (
    ("add", (ones, twos), 3),
    ("mul", (ones, twos), 2),
    ("div", (ones, twos), 0.5),
    ("pow", (twos, twos), 4),
    ("sigmoid", (ones,), 1 / (1 + np.exp(-1))),
    ("tanh", (ones,), np.tanh(1)),
    ("gelu", (ones,), 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * 1.044715))),
    ("silu", (ones,), 1 / (1 + np.exp(-1))),
    ("swiglu", (ones, twos), 2 / (1 + np.exp(-1))),
    ("exp2", (ones,), 2),
    ("exp", (ones,), np.e),
    ("log2", (twos,), 1),
    ("sqrt", (ones,), 1),
    ("rsqrt", (ones,), 1),
    ("softmax", (twos,), 1 / 32),
    ("rms_norm", (twos, gain), 1),
):
    op = getattr(mf.ops, name)
    result = op(*args)
    check(
        isinstance(result, mf.Acts)
        and result.width == 16
        and result.shape == ones.shape
        and np.allclose(result.decode(), expected, rtol=1e-4)
        and op(*args, ko=result.kx).to_bytes() == result.to_bytes(),
        f"mf.ops.{name}: values, representation and fixed exponent",
    )
check(
    np.allclose(
        mf.ops.softmax(mf.ops.swiglu(ones, twos)).decode(), 1 / 32, rtol=1e-4
    ),
    "chain mf.ops outputs directly",
)

# a list as input, and the errors
w = mf.Weights.encode([[0.5, -1.0] * 16] * 3, 4, 16)
check(w.shape == (3, 32), "a list as input")
for bad, status in (
    (
        lambda: mf.Weights.encode(np.ones((2, 32)), 5, 16),
        mf._capi.ERROR_ARGUMENT,
    ),
    (lambda: mf.Weights.from_bytes(b"junk" * 16), mf._capi.ERROR_FORMAT),
    (lambda: mf.Acts.encode(np.ones((2, 40))), mf._capi.ERROR_ARGUMENT),
    (
        lambda: mf.gemm(w, mf.Acts.encode(np.ones((1, 64)))),
        mf._capi.ERROR_ARGUMENT,
    ),
):
    try:
        bad()
        check(False, "an invalid call did not raise")
    except mf.MFError as e:
        check(
            e.status == status and str(e),
            f"an invalid call raised status {e.status} ({e}), "
            f"expected {status}",
        )
try:
    mf.Weights.encode(np.ones(32), 4, 16)
    check(False, "a 1-D array was accepted")
except ValueError:
    check(True, "")
for bad in (
    lambda: mf.Weights.encode(np.ones((1, 32)), width=4.9),
    lambda: mf.Weights.encode(np.ones((1, 32)), block=16.9),
    lambda: mf.Weights.encode(
        np.ones((1, 32)), profile="q", steps=[1, 2, 3, 263]
    ),
    lambda: mf.Weights.encode(
        np.ones((1, 32)), profile="q", steps=[1, 2, 3, 1.5]
    ),
    lambda: mf.Acts.encode(np.ones((1, 32)), kx=2**32 - 4),
    lambda: mf.Acts.encode(np.ones((1, 32)), kx=-4.5),
    lambda: mf.gemm(w, mf.Acts.encode(np.ones((1, 32))), ko=2**32 + 1),
    lambda: mf.ops.silu(ones, ko=2**32 + 1),
    lambda: mf.ops.add(ones, gain),
    lambda: mf.ops.add(ones, np.ones((2, 32))),
    lambda: mf.ops.rms_norm(ones, twos),
    lambda: mf.ops.rms_norm(ones, gain, eps=0),
):
    try:
        bad()
        check(False, "an invalid numeric argument was accepted")
    except (TypeError, ValueError):
        check(True, "")
for width in (8, 16):
    data = bytearray(mf.Acts.encode(np.ones((1, 32)), width).to_bytes())
    data[16 + 32 * (width // 8)] |= 128
    try:
        mf.Acts.from_bytes(data)
        check(False, "reserved scale bit was accepted")
    except mf.MFError as e:
        check(e.status == mf._capi.ERROR_FORMAT, "invalid scale byte status")
for value in (1e-40, 1e100):
    try:
        mf.Weights.encode(np.full((1, 32), value, dtype=np.float64))
        check(False, "an unrepresentable tensor scale was accepted")
    except mf.MFError as e:
        check(
            e.status == mf._capi.ERROR_ARGUMENT and "scale" in str(e),
            "unrepresentable tensor scale status",
        )
print(
    f"package: {cases} checks, {'OK' if not fails else 'FAILED'} "
    f"({fails} failures)"
)
sys.exit(fails != 0)
