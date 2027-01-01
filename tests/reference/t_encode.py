# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The encoders of libmf against the reference encoders in Python: BSMF
(bsmf_bytes.encode) for every width, kernel and other block sizes, with the
same header, tensor scale, steps and row codes, a tensor that decodes, and a
squared error within a tolerance of the reference (the search over the relative
codes and over the range q is the encoder's choice),
shapes and distributions (row scales over many octaves, zero rows, an all-zero
tensor, values on the nodes and on the midpoints, float32 inputs, tiny and huge
magnitudes); the encoders of the activations (MF8-A, MF16-A) are checked
against their references in t_bsmf.py. Invalid inputs return an error. The
tensors run in parallel worker processes (tests/support/harness.py).
Usage: MF_LIBRARY=<build>/libmf.so python3 tests/reference/t_encode.py
(ctest: python_t_encode)
"""
import ctypes, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "support")
)
from bsmf_bytes import decode, encode, element_table, same_quality, LANE, DWORD
import harness

harness.limit_threads()
lib = ctypes.CDLL(os.environ["MF_LIBRARY"])
P, SZ, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
for name, res, args in (
    ("mf_weights_encode_f64", I, [P, SZ, SZ, I, I, I, I, P, P]),
    ("mf_weights_bytes", P, [P, P]),
    ("mf_weights_free", None, [P]),
    ("mf_acts_encode_f64", I, [P, SZ, SZ, I, P]),
    ("mf_acts_bytes", P, [P, P]),
    ("mf_acts_free", None, [P]),
):
    getattr(lib, name).restype = res
    getattr(lib, name).argtypes = args
check = harness.check
K8 = element_table(8)


def c_bsmf(W, b, w, layout=LANE, steps=None, fit=False):
    """The bytes of the C++ BSMF encoder, or the status of its refusal.
    Profile Q: the given steps, or (fit) the steps fitted by the encoder."""
    h = ctypes.c_void_p()
    W = np.ascontiguousarray(W, np.float64)
    table = None if steps is None else (ctypes.c_uint8 * len(steps))(*steps)
    rc = lib.mf_weights_encode_f64(
        W.ctypes.data,
        W.shape[0],
        W.shape[1],
        w,
        b,
        layout,
        int(steps is not None or fit),
        table,
        ctypes.byref(h),
    )
    if rc:
        return rc
    n = ctypes.c_size_t()
    p = lib.mf_weights_bytes(h, ctypes.byref(n))
    out = ctypes.string_at(p, n.value)
    lib.mf_weights_free(h)
    return out


def c_acts(X, format):
    """The status of the C++ activation encoder (0: MF8-A, 1: MF16-A) for the
    doubles X."""
    h = ctypes.c_void_p()
    X = np.ascontiguousarray(X, np.float64)
    rc = lib.mf_acts_encode_f64(
        X.ctypes.data, X.shape[0], X.shape[1], format, ctypes.byref(h)
    )
    if not rc:
        lib.mf_acts_free(h)
    return rc


def weights(dist, rows, cols, b, w, rng):
    if dist == "laplace":  # rows over many octaves
        return rng.laplace(size=(rows, cols)) * np.exp(
            rng.normal(0, 2, (rows, 1))
        )
    if dist == "gauss":
        return rng.standard_normal((rows, cols))
    if dist == "zero_rows":
        W = rng.laplace(size=(rows, cols))
        W[::3] = 0
        return W
    if dist == "zeros":
        return np.zeros((rows, cols))
    if dist == "float32":
        return (
            (
                rng.laplace(size=(rows, cols))
                * np.exp(rng.normal(0, 1, (rows, 1)))
            )
            .astype(np.float32)
            .astype(np.float64)
        )
    if dist == "nodes":
        # values on the nodes and on the midpoints of the element lattice,
        # under one scale per row
        K = element_table(w).astype(np.float64)
        mids = (K[1:] + K[:-1]) / 2
        pts = np.r_[K, mids]
        return (
            pts[rng.integers(0, len(pts), (rows, cols))]
            * np.sign(rng.standard_normal((rows, cols)))
            * 2.0 ** rng.integers(-8, 8, (rows, 1))
        )
    if dist == "tiny":
        return rng.laplace(size=(rows, cols)) * 1e-30
    if dist == "huge":
        return rng.laplace(size=(rows, cols)) * 1e30
    if dist == "sparse":
        return rng.laplace(size=(rows, cols)) * (
            rng.random((rows, cols)) < 0.05
        )
    raise ValueError(dist)


DISTS = (
    "laplace",
    "gauss",
    "zero_rows",
    "zeros",
    "float32",
    "nodes",
    "tiny",
    "huge",
    "sparse",
)


def bsmf_task(task):
    w, b, rows, cols, dist, layout, steps, seed = task
    W = weights(dist, rows, cols, b, w, np.random.default_rng(seed))
    got, want = c_bsmf(W, b, w, layout, steps), encode(W, b, w, layout, steps)
    profile = "Q" if steps else "U"
    # the tensor of at most 2^16 elements is searched over every range: the
    # same quality as the reference up to float32 rounding; a larger one starts
    # from the range that wins on the weights of models and may end within a
    # percent of it
    reason = same_quality(
        got, want, W, rel=1e-3 if W.size <= 1 << 16 else 2e-2
    )
    check(
        reason is None,
        f"BSMF{w} b={b} {rows}x{cols} {dist} layout {layout} "
        f"profile {profile}: the C++ tensor is not as good as "
        f"bsmf_bytes.encode: {reason}"
        + ("" if isinstance(got, bytes) else f" (status {got})"),
    )


def main():
    pool = harness.Pool()
    tasks = []
    for w in (4, 6, 8):
        H = {4: 4, 6: 8, 8: 16}[w]
        steps_q = [
            1 + (3 * g + w) % 5 for g in range(H)
        ]  # a table of profile Q whose largest lattice integer stays below 2048
        for b in (8, 16, 32):
            for rows, cols in (
                (1, 96),
                (3, 96),
                (48, 288),
                (130, 96),
                (17, 2016),
                (64, 1056),
                (33, 40),
            ):
                if cols % b:
                    continue
                for dist in DISTS:
                    for layout in (LANE, DWORD):
                        tasks.append(
                            (w, b, rows, cols, dist, layout, None, len(tasks))
                        )
                    tasks.append(
                        (w, b, rows, cols, dist, DWORD, steps_q, len(tasks))
                    )
    # a tensor of more than 2^20 elements chooses its range q on a sample of its
    # rows: one such tensor for each width, against the exhaustive reference
    for w in (4, 6, 8):
        tasks.append((w, 16, 1152, 1024, "gauss", DWORD, None, len(tasks)))
    pool.run(bsmf_task, tasks)
    print(
        f"BSMF encoder: {len(tasks)} tensors, "
        f"{'OK' if not harness.failures() else 'FAILED'}"
    )
    nf = harness.failures()
    pool.close()
    # profile Q fitted by the encoder: a Q tensor with positive steps whose
    # squared error is not above that of profile U (the sample is the whole
    # tensor)
    for w in (4, 6, 8):
        for b in (8, 16):
            rng = np.random.default_rng(w * b)
            Wf = rng.laplace(size=(24, 256)) * np.exp(
                rng.normal(0, 0.5, (24, 1))
            )
            fitted, plain = c_bsmf(Wf, b, w, DWORD, None, True), c_bsmf(
                Wf, b, w, DWORD
            )
            H = {4: 4, 6: 8, 8: 16}[w]
            valid = (
                isinstance(fitted, bytes)
                and fitted[21] == 1
                and min(fitted[24 : 24 + H]) >= 1
            )

            def error(data):
                return float(
                    ((decode(data).astype(np.float64) - Wf) ** 2).sum()
                )

            check(
                valid and error(fitted) <= error(plain) * (1 + 1e-9),
                f"BSMF{w} b={b}: the fitted profile Q is not a valid tensor or "
                "is worse than profile U",
            )
    # invalid inputs: an error status, no tensor
    bad = np.ones((4, 64))
    nan = bad.copy()
    nan[1, 5] = np.nan
    inf = bad.copy()
    inf[2, 7] = -np.inf
    check(
        c_bsmf(nan, 16, 4) == 1 and c_bsmf(inf, 16, 4) == 1,
        "BSMF: NaN or an infinity accepted",
    )
    check(
        c_bsmf(bad, 16, 5) == 1
        and c_bsmf(bad, 24, 4) == 1
        and c_bsmf(bad, 0, 4) == 1
        and c_bsmf(bad, 256, 4) == 1
        and c_bsmf(bad, 4, 4) == 1,
        "BSMF: an invalid width or block accepted",
    )
    check(
        c_bsmf(bad, 16, 4, 2) == 1
        and c_bsmf(bad, 16, 4, LANE, [0, 1, 1, 1]) == 1
        and c_bsmf(bad, 16, 6, LANE, [255] * 8) == 1,
        "BSMF: an invalid layout or table of steps accepted",
    )
    check(
        c_bsmf(np.ones((0, 64)), 16, 4) == 1, "BSMF: an empty tensor accepted"
    )
    check(
        c_acts(nan, 0) == 1
        and c_acts(nan, 1) == 1
        and c_acts(inf, 0) == 1
        and c_acts(inf, 1) == 1,
        "MF8-A, MF16-A: NaN or an infinity accepted",
    )
    check(
        c_acts(np.ones((4, 40)), 0) == 1 and c_acts(np.ones((4, 40)), 1) == 1,
        "MF8-A, MF16-A: rows that are not a multiple of 32 accepted",
    )
    print(f"invalid inputs: {'OK' if harness.failures() == nf else 'FAILED'}")
    print(
        f"encoders: {'OK' if not harness.failures() else 'FAILED'} "
        f"({harness.failures()} failures)"
    )
    return harness.failures() != 0


if __name__ == "__main__":
    sys.exit(main())
