# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The CPU kernels of libmf (through its C interface) against exact Python
integer arithmetic: exact results acc Q (128 bit), MF16 output codes, and the
rounding itself.
Weights: BSMF bytes from tests/reference/bsmf_bytes.py, with the range q of the
relative code chosen by the encoder or set to any q of the format (the C++
table T of every q is checked against its definition); activations: MF8 codes
with a static power-of-two scale (header 'MFAC').
MF8-A activations (a scale byte 8 x + i per block of 32: mu = 8 + i,
x = 0..15) are tested with every scale code, the reference encoder and the
static-equals-A identity.
MF16-A outputs (a scale byte per block of 32 output features of a token, see
include/mf/formats/mf16a.hpp) are checked against an independent exact
reference (Fractions, linear search of the scale byte): the scale rule at its
boundaries, the division rounding, the block encoder, and the kernels (fast
and scalar) with their codes, scale bytes, padding and the static identity.
The value sets and the operand sets run in parallel worker processes
(tests/support/harness.py), every task with its own generators.
Usage: MF_LIBRARY=<build>/libmf.so python3 tests/reference/t_bsmf.py
(ctest: python_t_bsmf; a library with a mutated scale rule must fail it,
tests/README.md)
"""
import ctypes, sys, os, struct, random
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "support")
)
from bsmf_bytes import encode, decode_int, element_table, DWORD
import harness

harness.limit_threads()
lib = ctypes.CDLL(os.environ["MF_LIBRARY"])
P, SZ, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
for name, res, args in (
    ("mf_weights_load", I, [P, SZ, P]),
    ("mf_acts_load", I, [P, SZ, P]),
    ("mf_acts_encode_f64", I, [P, SZ, SZ, I, P]),
    ("mf_acts_encode_mf8a_f32", I, [P, SZ, SZ, I, P]),
    ("mf_acts_encode_mf16a_f32", I, [P, SZ, SZ, I, P]),
    ("mf_acts_bytes", P, [P, P]),
    ("mf_weights_free", None, [P]),
    ("mf_acts_free", None, [P]),
    ("mf_gemm", I, [P, P, P, P]),
    ("mf_last_error", ctypes.c_char_p, []),
    ("mf_round_mf16", ctypes.c_uint16, [ctypes.c_int64, ctypes.c_uint64, I]),
    (
        "mf_round_mf16_div",
        ctypes.c_uint16,
        [ctypes.c_int64, ctypes.c_uint64, I, ctypes.c_uint32],
    ),
    (
        "mf_mf16a_scale_byte",
        ctypes.c_uint32,
        [ctypes.c_uint64, ctypes.c_uint64, I],
    ),
    ("mf_mf16a_encode", I, [P, P, SZ, SZ, I, P, P]),
    ("mf_rel_table", I, [I, P]),
):
    getattr(lib, name).restype = res
    getattr(lib, name).argtypes = args


class Output(ctypes.Structure):
    _fields_ = [
        ("format", I),
        ("ko", I),
        ("codes", P),
        ("scales", P),
        ("values", P),
        ("exact_hi", P),
        ("exact_lo", P),
    ]


class Options(ctypes.Structure):
    _fields_ = [
        ("device", I),
        ("kernel", I),
        ("cuda_device", I),
        ("stream", P),
    ]


def _gemm(a, x, ko, hi, lo, codes, scales, kernel):
    """The product of the C interface: BSMF bytes a, activation bytes x, the
    MF16 (scales None) or MF16-A output; kernel 0 the fast kernels, 1 the
    scalar reference."""
    w, t = ctypes.c_void_p(), ctypes.c_void_p()
    if lib.mf_weights_load(a, len(a), ctypes.byref(w)) or lib.mf_acts_load(
        x, len(x), ctypes.byref(t)
    ):
        raise RuntimeError(lib.mf_last_error().decode())
    y = Output(1 if scales else 0, ko, codes, scales, None, hi, lo)
    o = Options(0, kernel, 0)
    rc = lib.mf_gemm(w, t, ctypes.byref(y), ctypes.byref(o))
    lib.mf_weights_free(w)
    lib.mf_acts_free(t)
    return rc


def bsmf_gemm(a, na, x, nx, ko, hi, lo, code):
    return _gemm(a, x, ko, hi, lo, code, None, 0)


def bsmf_gemm_ref(a, na, x, nx, ko, hi, lo, code):
    return _gemm(a, x, ko, hi, lo, code, None, 1)


def bsmf_gemm_a(a, na, x, nx, ko, hi, lo, codes, scales):
    return _gemm(a, x, ko, hi, lo, codes, scales, 0)


def bsmf_gemm_a_ref(a, na, x, nx, ko, hi, lo, codes, scales):
    return _gemm(a, x, ko, hi, lo, codes, scales, 1)


def mfa_encode(X, width=8, kx=None):
    """The bytes of the C++ MF8-A (width 8) or MF16-A (width 16) encoder for
    the rows x cols doubles X (kx given: the float32 values of X with that
    exponent), or None if it refuses them."""
    t = ctypes.c_void_p()
    if kx is None:
        X = np.ascontiguousarray(X, np.float64)
        if lib.mf_acts_encode_f64(
            X.ctypes.data,
            X.shape[0],
            X.shape[1],
            0 if width == 8 else 1,
            ctypes.byref(t),
        ):
            return None
    else:
        X = np.ascontiguousarray(X, np.float32)
        if (
            lib.mf_acts_encode_mf8a_f32
            if width == 8
            else lib.mf_acts_encode_mf16a_f32
        )(X.ctypes.data, X.shape[0], X.shape[1], kx, ctypes.byref(t)):
            return None
    n = ctypes.c_size_t()
    p = lib.mf_acts_bytes(t, ctypes.byref(n))
    b = ctypes.string_at(p, n.value)
    lib.mf_acts_free(t)
    return b


# M >= 128: more than four groups of 32 rows, a partial group and a partial
# 128-row tile
SHAPES = (
    (5, 3, 64),
    (16, 7, 256),
    (3, 1, 96),
    (33, 5, 160),
    (2, 40, 544),
    (71, 3, 96),
    (32, 2, 64),
    (97, 1, 32),
    (130, 3, 64),
    (161, 5, 96),
    (260, 2, 32),
)
K8 = element_table(8)  # MF8-U lattice integers by magnitude index
KNEE, TOP = 17408, 32767
KMAX = 48126  # K16 of the top node of MF16-U


def act_bytes_a(codes, scales, kx):
    """MF8-A (uint8 codes) or MF16-A (uint16 codes) activation tensor bytes
    from (N, K) codes and (N, K / 32) scale bytes."""
    n, k = codes.shape
    w = 8 * codes.dtype.itemsize
    st = (k * w // 8 + 15) // 16 * 16
    sst = (k // 32 + 15) // 16 * 16
    body = np.zeros((n, st // (w // 8)), codes.dtype)
    body[:, :k] = codes
    sb = np.zeros((n, sst), np.uint8)
    sb[:, : k // 32] = scales
    return (
        b"MFAC"
        + struct.pack("<BBhII", w, 1, kx, n, k)
        + body.astype(codes.dtype.newbyteorder("<")).tobytes()
        + sb.tobytes()
    )


def mm_of(byte):
    return (8 + (int(byte) & 7)) << ((int(byte) >> 3) & 15)


def encode_act_a(X, kx=None):
    """Reference encoder of MF8-A: the smallest mu 2^x (mu 8..15) not below
    amax 32 / (182 2^kx) per block of 32, kx (none: puts the smallest nonzero
    block at x = 0), x clamped to 0..15, zero blocks byte 0; elements to the
    nearest MF8-U node (ties toward the smaller magnitude),
    y = |v| 32 / (mu 2^(x + kx)).
    """
    n, k = X.shape
    Xb = np.abs(X).reshape(n, k // 32, 32)
    q = Xb.max(axis=2) * 32.0 / 182.0
    nz = q[q > 0]
    if kx is None:
        kx = 0
        if nz.size:
            f, e = np.frexp(nz.min() / 8.0)
            kx = int(e - 1 if f == 0.5 else e)
    sc = np.zeros(q.shape, np.uint8)
    mu_x = np.ones(q.shape)
    for i in range(n):
        for j in range(q.shape[1]):
            mu, xe = 8, 0
            if q[i, j] > 0:
                r = np.ldexp(q[i, j], -kx)
                if r > 8:
                    _, e = np.frexp(r)
                    xe = max(0, int(e) - 4)
                    mu = int(np.ceil(np.ldexp(r, -xe)))
                    if mu > 15:
                        mu, xe = 8, xe + 1
                    mu = max(mu, 8)
                    if xe > 15:
                        xe, mu = 15, 15
            sc[i, j] = 8 * xe + (mu - 8)
            mu_x[i, j] = np.ldexp(float(mu), xe + kx)
    y = np.abs(X).reshape(n, k // 32, 32) * 32.0 / mu_x[:, :, None]
    mid = (K8[1:] + K8[:-1]) / 2.0
    m = np.searchsorted(mid, y, side="left")
    codes = (
        (m | np.where((X.reshape(n, k // 32, 32) < 0) & (m > 0), 128, 0))
        .astype(np.uint8)
        .reshape(n, k)
    )
    return codes, sc, kx


def k16(m):
    return m if m <= KNEE else 2 * m - KNEE


def ref_round_r(r, neg):
    """MF16-U code of the nearest node to the position r >= 0 (a Fraction), by
    exact comparison of the neighbours (ties toward the smaller magnitude)."""
    est = (
        r if r <= KNEE else Fraction(KNEE, 2) + r / 2
    )  # magnitude index at which K(m) = r
    c = int(est)
    cands = [m for m in (c - 1, c, c + 1, c + 2) if 0 <= m <= TOP]
    best = (
        min(cands, key=lambda m: (abs(r - k16(m)), m)) if r <= k16(TOP) else TOP
    )
    return 0 if best == 0 else best | (0x8000 if neg else 0)


def ref_round(num, E):
    """MF16-U code of the nearest node to num 2^E."""
    return ref_round_r(Fraction(abs(num)) * Fraction(2) ** E, num < 0)


def a_scale_ref(rs):
    """MF16-A scale byte of a block with the positions rs (Fractions,
    N_j 2^E): the smallest c = 8 x + i, s = (8 + i) 2^x, with
    s Kmax / 8 >= max |r|; 0 for a zero block, 127 if none suffices."""
    mx = max((abs(r) for r in rs), default=Fraction(0))
    if mx == 0:
        return 0
    for c in range(128):
        if Fraction((8 + (c & 7)) << (c >> 3)) * KMAX / 8 >= mx:
            return c
    return 127


def a_encode_ref(R):
    """MF16-A encoding of an (M, N) object array of positions r = N_j 2^E:
    codes (N, ystride) and scale bytes (N, sstride), absent elements and
    padding zero."""
    M, N = R.shape
    ys = (M * 2 + 15) // 16 * 8
    ss = ((M + 31) // 32 + 15) // 16 * 16
    codes = np.zeros((N, ys), np.uint16)
    scales = np.zeros((N, ss), np.uint8)
    for n in range(N):
        for b in range((M + 31) // 32):
            rs = [R[m, n] for m in range(32 * b, min(M, 32 * b + 32))]
            c = a_scale_ref(rs)
            scales[n, b] = c
            s = Fraction((8 + (c & 7)) << (c >> 3))
            for m in range(32 * b, min(M, 32 * b + 32)):
                codes[n, m] = ref_round_r(abs(R[m, n]) * 8 / s, R[m, n] < 0)
    return codes, scales


def to_i128(hi, lo):
    return (int(hi) << 64) | int(lo)


def with_q(a, q):
    # the same tensor with another range q of the relative code (header byte 6)
    return a[:6] + bytes([q]) + a[7:]


check = harness.check


def rnd(num, E):
    return lib.mf_round_mf16(
        num >> 64, num & (2**64 - 1), E
    )  # two's complement halves of the 128-bit value


def rnd_div(num, E, mu):
    return lib.mf_round_mf16_div(num >> 64, num & (2**64 - 1), E, mu)


def need(P, e3):
    return lib.mf_mf16a_scale_byte(P >> 64, P & (2**64 - 1), e3)


# ---- the value sets: the rounding of num 2^E, of num 2^E / mu (exact
# division), the scale rule at its boundaries
def round_values(rng):
    """Random values, ties, knee, top, zero, signs, extreme exponents."""
    vals = []
    for _ in range(20000):
        bits = int(rng.integers(1, 83))
        num = int(rng.integers(0, 2 ** min(bits, 62))) << max(
            bits - 62, 0
        ) | int(rng.integers(0, 2 ** min(bits, 20)))
        vals.append(
            (
                num * (1 if rng.random() < 0.5 else -1),
                int(rng.integers(-110, 30)),
            )
        )
    for m in list(range(0, 40)) + [
        KNEE - 2,
        KNEE - 1,
        KNEE,
        KNEE + 1,
        KNEE + 2,
        TOP - 2,
        TOP - 1,
        TOP,
        TOP + 1,
        TOP + 5,
    ]:  # ties and neighbours of every kind of node
        for s in (1, 3, 17, 40):
            for d in (-1, 0, 1):
                mid2 = (
                    (k16(m) + k16(m + 1)) if m < TOP else 2 * k16(TOP)
                )  # twice the midpoint to the next node
                for sign in (1, -1):
                    vals.append((sign * (mid2 * 2 ** (s - 1) + d), -s))
    vals += [
        (0, 0),
        (0, -5),
        (1, -300),
        (-1, -300),
        (1, 300),
        (-1, 300),
        (2**82, -100),
        (2**82, 60),
        (2**82 - 1, -134),
        (1, -1),
        (1, 0),
        (3, -1),
        (-3, -1),
    ]
    # a shift by s that leaves 2^64 - 1 and rounds up (both shifts of the
    # rounding: E = -s and 1 - s)
    for s in range(1, 63):
        for d in (-1, 0, 1, 2 ** (s - 1) - 1, 2 ** (s - 1), 2 ** (s - 1) + 1):
            for e in (-s, 1 - s):
                for sign in (1, -1):
                    vals.append((sign * (2 ** (64 + s) - d), e))
    return vals


def div_values(rng):
    dv = []
    for _ in range(30000):
        bits = int(rng.integers(1, 83))
        num = int(rng.integers(0, 2 ** min(bits, 62))) << max(
            bits - 62, 0
        ) | int(rng.integers(0, 2 ** min(bits, 20)))
        dv.append(
            (
                num * (1 if rng.random() < 0.5 else -1),
                int(rng.integers(-110, 40)),
                int(rng.integers(8, 16)),
            )
        )
    # ties and their neighbours: the position is the midpoint of two nodes,
    # +- one unit
    for mu in range(8, 16):
        for m in list(range(0, 40)) + [
            KNEE - 2,
            KNEE - 1,
            KNEE,
            KNEE + 1,
            KNEE + 2,
            TOP - 2,
            TOP - 1,
            TOP,
            TOP + 1,
            TOP + 5,
        ]:
            for s in (1, 2, 3, 5, 17, 40, 70):
                mid2 = (k16(m) + k16(m + 1)) if m < TOP else 2 * k16(TOP)
                for d in (-1, 0, 1):
                    for sign in (1, -1):
                        dv.append(
                            (sign * (mid2 * mu * 2 ** (s - 1) + d), -s, mu)
                        )
        for k in (
            mu,
            2 * mu,
            3 * mu,
            KNEE * mu,
            (KNEE + 1) * mu,
            (KNEE + 2) * mu,
            2**21 * mu,
            2**21 * mu - 1,
            2**21,
        ):  # exact multiples of mu and the range limit of the division
            for e in (0, -1, -2, -9, 3):
                dv += [(k, e, mu), (k + 1, e, mu), (-k, e, mu), (k - 1, e, mu)]
    dv += [
        (0, 0, 8),
        (0, -5, 15),
        (1, -300, 9),
        (1, 300, 9),
        (-1, 300, 15),
        (2**106, -100, 15),
        (2**106, 60, 8),
        (2**106 - 1, -134, 11),
        (1, -127, 8),
        (1, -128, 8),
        (2**106, -127, 8),
        (3, -1, 8),
        (-3, -1, 8),
    ]
    return dv


def need_values(rng):
    # scale rule: P 2^e3 against s Kmax = (8 + i) 2^x Kmax, exactly at the
    # boundary and one unit of P either side
    nd = []
    for e3 in list(range(-46, 8)) + [-127, -128, -130, -200, 20, 40, 100]:
        for x in (0, 1, 2, 3, 7, 14, 15):
            for i in range(8):
                T = (
                    KMAX * (8 + i) * 2**x
                )  # the largest P 2^e3 that the scale (i, x) holds
                if e3 > 0 and T % (1 << e3):
                    # the boundary must be a multiple of the unit of P 2^e3
                    continue
                P = T << -e3 if e3 <= 0 else T >> e3
                for d in (-2, -1, 0, 1, 2):
                    if 0 <= P + d < 2**108:
                        nd.append((P + d, e3))
    # also the first scales around every byte: P 2^e3 = s Kmax with E = -20
    # (e3 = -17)
    for c in range(128):
        T = KMAX * (8 + (c & 7)) * 2 ** (c >> 3)
        for d in (-1, 0, 1):
            nd.append((T * 2**17 + d, -17))
    for _ in range(30000):
        nd.append(
            (
                int(rng.integers(0, 2**62)) << int(rng.integers(0, 46))
                | int(rng.integers(0, 2**30)),
                int(rng.integers(-150, 70)),
            )
        )
    nd += [
        (0, 0),
        (0, -50),
        (0, 40),
        (1, -200),
        (1, 0),
        (1, 35),
        (1, 34),
        (2**106, 0),
        (2**106, -100),
        (2**106, -72),
        (2**106, -71),
        (2**107 - 1, -127),
        (3, -1),
    ]
    return nd


def bad_values(task):
    """The values of one chunk where the C rounding differs from the exact
    reference."""
    kind, chunk = task
    if kind == "round":
        return [
            (n, e, rnd(n, e), ref_round(n, e))
            for n, e in chunk
            if rnd(n, e) != ref_round(n, e)
        ]
    if kind == "div":
        return [
            (
                n,
                e,
                mu,
                rnd_div(n, e, mu),
                ref_round_r(Fraction(abs(n)) * Fraction(2) ** e / mu, n < 0),
            )
            for n, e, mu in chunk
            if rnd_div(n, e, mu)
            != ref_round_r(Fraction(abs(n)) * Fraction(2) ** e / mu, n < 0)
        ]
    return [
        (
            P,
            e3,
            need(P, e3),
            a_scale_ref([Fraction(P) * Fraction(2) ** (e3 - 3)]),
        )
        for P, e3 in chunk
        if need(P, e3) != a_scale_ref([Fraction(P) * Fraction(2) ** (e3 - 3)])
    ]


# ---- the MF16-A block encoder
def encode_c(num, E):
    M, N = num.shape
    ys = (M * 2 + 15) // 16 * 8
    ss = ((M + 31) // 32 + 15) // 16 * 16
    hi = np.array([[v >> 64 for v in row] for row in num], dtype=np.int64)
    lo = np.array(
        [[v & (2**64 - 1) for v in row] for row in num], dtype=np.uint64
    )
    cd = np.full(N * ys, 0xABCD, np.uint16)
    sc = np.full(N * ss, 0xAB, np.uint8)
    assert (
        lib.mf_mf16a_encode(
            hi.ctypes.data,
            lo.ctypes.data,
            M,
            N,
            E,
            cd.ctypes.data,
            sc.ctypes.data,
        )
        == 0
    )
    return cd.reshape(N, ys), sc.reshape(N, ss)


def block_nums(M, N, E, kind, rng, pr):
    """Exact values N_j for the block encoder: random, zero blocks, mixed
    signs, exact scale boundaries, ties of the elements, saturation."""
    num = np.zeros((M, N), dtype=object)
    for n in range(N):
        for b in range((M + 31) // 32):
            lo_, hi_ = 32 * b, min(M, 32 * b + 32)
            k = (
                kind
                if kind != "mixed"
                else ("zero", "rand", "bound", "tie", "sat", "small")[
                    int(rng.integers(0, 6))
                ]
            )
            c = int(rng.integers(0, 128))
            s = (8 + (c & 7)) << (c >> 3)
            T = Fraction(
                s * KMAX, 8
            )  # positions below T are held by the scale c
            if k == "zero":
                continue
            for m in range(lo_, hi_):
                bits = int(rng.integers(1, 60))
                v = int(rng.integers(0, 2**bits))
                num[m, n] = v * (1 if rng.random() < 0.5 else -1)
            if k == "small":
                for m in range(lo_, hi_):
                    num[m, n] = int(rng.integers(-3, 4))
            if k in ("bound", "sat", "tie"):
                # one element exactly at the threshold of the byte c (or one
                # unit of N above / below it), the others below it
                unit = Fraction(2) ** E  # a position of N = 1
                Nb = (
                    T / unit
                )  # the value of N at the threshold; only if it is an integer
                if Nb.denominator != 1 or Nb > 2**106:
                    continue
                Nb = int(Nb)
                d = (
                    (-1, 0, 1)[int(rng.integers(0, 3))]
                    if k == "bound"
                    else (0 if k == "tie" else 3)
                )
                hi_idx = int(rng.integers(lo_, hi_))
                num[hi_idx, n] = (Nb + d) * (1 if rng.random() < 0.5 else -1)
                for m in range(lo_, hi_):
                    if m != hi_idx:
                        num[m, n] = pr.randint(0, Nb) * (
                            1 if rng.random() < 0.5 else -1
                        )
                if (
                    k == "tie"
                ):  # elements at the midpoints of nodes under the scale
                    for m in range(lo_, hi_):
                        if m == hi_idx:
                            continue
                        mm = int(rng.integers(0, TOP))
                        y2 = k16(mm) + k16(mm + 1)  # twice the midpoint
                        v = (
                            Fraction(y2 * s, 16) / unit
                        )  # N with N 2^E 8 / s = y2 / 2
                        if v.denominator == 1 and abs(v) <= Nb:
                            num[m, n] = int(v) * (
                                1 if rng.random() < 0.5 else -1
                            )
    return num


Rref = lambda num, E: np.array(
    [[Fraction(int(v)) * Fraction(2) ** E for v in row] for row in num],
    dtype=object,
)


def block_task(task):
    kind, E, M, N, seed = task
    rng, pr = np.random.default_rng(seed), random.Random(seed)
    num = block_nums(M, N, E, kind, rng, pr)
    cd, sc = encode_c(num, E)
    wc, ws = a_encode_ref(Rref(num, E))
    check(
        (cd == wc).all() and (sc == ws).all(),
        f"MF16-A block encoder {kind} E={E} {M}x{N}: differs from the exact "
        "reference",
    )


# ---- the kernels
def run(fn, a, x, ko):
    M, N = decode_int(a)[4], struct.unpack_from("<I", x, 8)[0]
    hi = np.empty(M * N, np.int64)
    lo = np.empty(M * N, np.uint64)
    cd = np.empty(M * N, np.uint16)
    assert (
        fn(
            a,
            len(a),
            x,
            len(x),
            ko,
            hi.ctypes.data,
            lo.ctypes.data,
            cd.ctypes.data,
        )
        == 0
    )
    return np.array(
        [to_i128(h, l) for h, l in zip(hi, lo)], dtype=object
    ).reshape(M, N), cd.reshape(M, N)


def mt_E(t, kx, ko):
    import math

    f, ex = math.frexp(abs(float(np.float32(t))))
    return int(math.ldexp(f, 24)) * (-1 if t < 0 else 1), ex - 24 + kx - ko


def run_a(fn, a, x, ko):
    M, N = decode_int(a)[4], struct.unpack_from("<I", x, 8)[0]
    ys = (M * 2 + 15) // 16 * 8
    ss = ((M + 31) // 32 + 15) // 16 * 16
    hi = np.empty(M * N, np.int64)
    lo = np.empty(M * N, np.uint64)
    cd = np.full(N * ys, 0xABCD, np.uint16)
    sc = np.full(N * ss, 0xAB, np.uint8)
    assert (
        fn(
            a,
            len(a),
            x,
            len(x),
            ko,
            hi.ctypes.data,
            lo.ctypes.data,
            cd.ctypes.data,
            sc.ctypes.data,
        )
        == 0
    )
    return (
        np.array([to_i128(h, l) for h, l in zip(hi, lo)], dtype=object).reshape(
            M, N
        ),
        cd.reshape(N, ys),
        sc.reshape(N, ss),
    )


def check_a(tag, a, xb, want, t, kx, ko):
    """MF16-A kernels (fast, reference) against the exact reference: codes,
    scale bytes, padding; and the static identity at an output scale that puts
    every block in the static range."""
    M, N = want.shape
    mt, E = mt_E(t, kx, ko)
    wc, ws = a_encode_ref(Rref(want * mt, E))
    for fa, name in ((bsmf_gemm_a, "fast"), (bsmf_gemm_a_ref, "reference")):
        got, cd, sc = run_a(fa, a, xb, ko)
        check(
            (got == want).all() and (cd == wc).all() and (sc == ws).all(),
            f"MF16-A {name} {tag}: exact results, codes or scale bytes differ",
        )
    mx = max((abs(int(v) * mt) for v in want.flat), default=0)
    ko2 = (
        ko + E - (14 - mx.bit_length()) if mx else ko
    )  # E2 = 14 - bit_length: |N| 2^E2 < 2^14
    if mx:
        check(
            mt_E(t, kx, ko2)[1] == 14 - mx.bit_length(),
            f"{tag}: output scale for the static identity",
        )
    got, cd, sc = run_a(bsmf_gemm_a, a, xb, ko2)
    _, cs = run(bsmf_gemm, a, xb, ko2)
    check(
        (sc[:, : (M + 31) // 32] == 0).all()
        and (cd[:, :M] == cs.T).all()
        and (cd[:, M:] == 0).all(),
        f"MF16-A {tag}: static identity (all scale bytes 0 = the static "
        "codes) fails",
    )


def check_kernels(tag, a, xb, X, Kx, kx, ko):
    """The fast and the scalar kernels against the exact integer product of
    the decoded operands, and their MF16 codes against the exact rounding."""
    Lw = decode_int(a)[0].astype(object)
    t = decode_int(a)[1]
    M, N = Lw.shape[0], X.shape[0]
    want = np.array(
        [[int((Lw[i] * Kx[j]).sum()) for j in range(N)] for i in range(M)],
        dtype=object,
    )
    tf = Fraction(float(np.float32(t)))
    for fn, name in ((bsmf_gemm, "fast"), (bsmf_gemm_ref, "reference")):
        got, cd = run(fn, a, xb, ko)
        check((got == want).all(), f"{name} {tag}: exact result differs")
        # MF16 codes: value = exact * t / 256 * 2^(kx - 5), position in units
        # of 2^(ko - 13): times 2^(13 - ko); r = n / d with d a power of two
        ok = True
        for i in range(M):
            for j in range(N):
                r = (
                    Fraction(int(want[i, j]))
                    * tf
                    / 256
                    * Fraction(2) ** (kx - 5 + 13 - ko)
                )
                ok &= int(cd[i, j]) == ref_round(
                    r.numerator, -(r.denominator.bit_length() - 1)
                )
        check(ok, f"{name} {tag}: MF16 codes differ")
    check_a(tag, a, xb, want, t, kx, ko)


def encode_act_a16(X, kx=None):
    """Reference encoder of MF16-A, exact: the position of x on the static
    lattice of MF16 is x 2^(13 - kx), the scale byte and the codes of a block
    follow the rule of the MF16-A output (a_encode_ref) on these positions;
    kx (none: the smallest that puts the smallest nonzero block at the byte 0:
    amax 65536 / Kmax / 8 <= 2^kx) from the same double arithmetic as the C++
    encoder. Returns the (N, K) uint16 codes, the (N, K / 32) scale bytes and
    kx.
    """
    n, k = X.shape
    if kx is None:
        q = (
            np.abs(X).reshape(n, k // 32, 32).max(axis=2)
            * 65536.0
            / float(KMAX)
        )
        nz = q[q > 0]
        kx = 0
        if nz.size:
            f, e = np.frexp(nz.min() / 8.0)
            kx = int(e - 1 if f == 0.5 else e)
    R = np.empty((k, n), dtype=object)
    for i in range(n):
        for j in range(k):
            R[j, i] = Fraction(float(X[i, j])) * Fraction(2) ** (13 - kx)
    codes, sc = a_encode_ref(R)
    return codes[:, :k], sc[:, : k // 32], kx


def mfa16_task(task):
    """MF16-A activations with every kind of scale byte, through the kernels
    (fast and reference) against exact Python integers."""
    w, b, (M, N, K), kind, seed = task
    rng = np.random.default_rng(seed)
    kx = int(rng.integers(-3, 4))
    ko = int(rng.integers(-4, 5))
    if kind == "encoded":
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        Xf = rng.laplace(size=(N, K)) * np.exp(
            rng.normal(0, 1.2, (N, K // 32)).repeat(32, axis=1)
        )
        X, SC, kx = encode_act_a16(Xf)
    elif kind == "extreme":
        # every element at the top node, the largest scale byte (x = 15,
        # mu = 15), top weights
        A = np.sign(rng.standard_normal((M, K))) * np.exp(
            rng.normal(0, 3, (M, 1))
        )
        X = (0x7FFF | (rng.integers(0, 2, (N, K)) << 15)).astype(np.uint16)
        SC = np.full((N, K // 32), 127, np.uint8)
    elif kind == "random":  # any codes and any scale bytes, mixed inside a row
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        X = rng.integers(0, 65536, (N, K)).astype(np.uint16)
        SC = rng.integers(0, 128, (N, K // 32)).astype(np.uint8)
    else:  # the corners x = 0 / 15 with mu = 8 / 15
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        X = rng.integers(0, 65536, (N, K)).astype(np.uint16)
        SC = np.array([0, 7, 120, 127], np.uint8)[
            rng.integers(0, 4, (N, K // 32))
        ]
    a = (
        encode(A, b, w, DWORD)
        if kind == "encoded"
        else with_q(encode(A, b, w, DWORD), int(rng.integers(1, 33)))
    )
    Kx = np.array(
        [
            [
                (-1 if c & 0x8000 else 1)
                * k16(int(c) & 0x7FFF)
                * mm_of(SC[j, k // 32])
                for k, c in enumerate(row)
            ]
            for j, row in enumerate(X)
        ],
        dtype=object,
    )
    check_kernels(
        f"MF16-A w={w} b={b} {M}x{N}x{K} {kind}",
        a,
        act_bytes_a(X, SC, kx),
        X,
        Kx,
        kx - 11,
        ko,
    )  # the library takes the exponent kx - 11 for the products of MF16-A


def mfa_task(task):
    """MF8-A activations with every kind of scale byte."""
    w, b, (M, N, K), kind, seed = task
    rng = np.random.default_rng(seed)
    kx = int(rng.integers(-3, 4))
    ko = int(rng.integers(-4, 5))
    if kind == "encoded":
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        Xf = rng.laplace(size=(N, K)) * np.exp(
            rng.normal(0, 1.2, (N, K // 32)).repeat(32, axis=1)
        )
        X, SC, kx = encode_act_a(Xf)
    elif kind == "extreme":
        # every element at the top node, the largest scale byte (x = 15,
        # mu = 15), top weights
        A = np.sign(rng.standard_normal((M, K))) * np.exp(
            rng.normal(0, 3, (M, 1))
        )
        X = (127 | (rng.integers(0, 2, (N, K)) << 7)).astype(np.uint8)
        SC = np.full((N, K // 32), 127, np.uint8)
    elif kind == "random":  # any codes and any scale bytes, mixed inside a row
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        X = rng.integers(0, 256, (N, K)).astype(np.uint8)
        SC = rng.integers(0, 128, (N, K // 32)).astype(np.uint8)
    else:  # the corners x = 0 / 15 with mu = 8 / 15
        A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, 0.7, (M, 1)))
        X = rng.integers(0, 256, (N, K)).astype(np.uint8)
        SC = np.array([0, 7, 120, 127], np.uint8)[
            rng.integers(0, 4, (N, K // 32))
        ]
    a = (
        encode(A, b, w, DWORD)
        if kind == "encoded"
        else with_q(encode(A, b, w, DWORD), int(rng.integers(1, 33)))
    )
    Kx = np.array(
        [
            [
                int(K8[c & 127])
                * (-1 if c & 128 else 1)
                * mm_of(SC[j, k // 32])
                for k, c in enumerate(row)
            ]
            for j, row in enumerate(X)
        ],
        dtype=object,
    )
    check_kernels(
        f"MF8-A w={w} b={b} {M}x{N}x{K} {kind}",
        a,
        act_bytes_a(X, SC, kx),
        X,
        Kx,
        kx,
        ko,
    )


def main():
    # before any kernel runs in this process: the workers are forked without
    # OpenMP threads
    pool = harness.Pool()
    rng = np.random.default_rng(4)
    # the table T of the relative code: C++ against the definition
    # T[k] = round(256 * 2^(-q k / 60)) for every range q of the format
    tq = np.zeros(16, np.int32)
    ok_t = True
    for q in range(1, 33):
        lib.mf_rel_table(q, tq.ctypes.data)
        ok_t &= tq.tolist() == [
            round(256 * 2 ** (-q * k / 60)) for k in range(16)
        ]
    check(ok_t, "relative code table: C++ and the definition differ")
    print("relative code tables, q = 1..32:", "OK" if ok_t else "FAILED")
    a_cases = 0
    for kind, name, vals in (
        ("round", "round_mf16", round_values(rng)),
        ("div", "round_mf16_div", div_values(rng)),
        ("need", "MF16-A scale rule", need_values(rng)),
    ):
        bad = [
            v
            for part in pool.map(
                bad_values, [(kind, c) for c in harness.chunks(vals)]
            )
            for v in part
        ]
        check(
            not bad,
            f"{name} differs from the exact reference in {len(bad)} of "
            f"{len(vals)} cases, e.g. {bad[:3]}",
        )
        if kind == "div":
            same = [
                (n, e)
                for n, e, _ in vals[:3000]
                if rnd_div(n, e, 8) != rnd(n, e - 3)
            ]
            check(
                not same,
                "round_mf16_div with mu = 8 differs from round_mf16 (static): "
                f"{same[:3]}",
            )
            bad += same
        print(f"{name}: {len(vals)} values, {'OK' if not bad else 'FAILED'}")
        if kind != "round":
            a_cases += len(vals)
    blocks = [
        (kind, E, M, N, 1000 + i)
        for i, (kind, E, (M, N)) in enumerate(
            (k, E, mn)
            for k in ("rand", "zero", "mixed", "bound", "sat", "tie", "small")
            for E in (-120, -61, -30, -13, -6, -3, 0, 5, 20)
            for mn in (
                (1, 2),
                (5, 1),
                (31, 2),
                (32, 3),
                (33, 2),
                (64, 1),
                (70, 2),
                (97, 1),
            )
            if not (k == "tie" and E > -3)
        )
    ]
    nf = harness.failures()
    pool.run(block_task, blocks)
    a_cases += len(blocks)
    print(
        "MF16-A block encoder: "
        f"{'OK' if harness.failures() == nf else 'FAILED'}"
    )
    # the kernels: MF8-A and MF16-A activations (after a check of the C++
    # encoders against the reference ones)
    Xe = rng.laplace(size=(5, 160)) * np.exp(
        rng.normal(0, 1.5, (5, 5)).repeat(32, axis=1)
    )
    Xe[2, 32:64] = 0
    Xe[3, :32] *= 1e-3
    codes, sc, kxe = encode_act_a(Xe)
    got_b = mfa_encode(Xe)
    want_b = act_bytes_a(codes, sc, kxe)
    check(got_b == want_b, "encoder: C++ and Python MF8-A tensors differ")
    check(
        int(sc.max()) < 128 and kxe == struct.unpack_from("<h", want_b, 6)[0],
        "encoder: scale byte range",
    )
    print(
        "MF8-A encoder: C++ and Python agree",
        "OK" if got_b == want_b else "FAILED",
    )
    check(
        mfa_encode(Xe[:, :150]) is None,
        "encoder: MF8-A rows of a length that is not a multiple of 32 are "
        "accepted",
    )
    codes16, sc16, kx16 = encode_act_a16(Xe)
    got16 = mfa_encode(Xe, 16)
    want16 = act_bytes_a(codes16, sc16, kx16)
    check(got16 == want16, "encoder: C++ and Python MF16-A tensors differ")
    check(
        int(sc16.max()) < 128
        and kx16 == struct.unpack_from("<h", want16, 6)[0],
        "encoder: MF16-A scale byte range",
    )
    print(
        "MF16-A encoder: C++ and Python agree",
        "OK" if got16 == want16 else "FAILED",
    )
    check(
        mfa_encode(Xe[:, :150], 16) is None,
        "encoder: MF16-A rows of a length that is not a multiple of 32 are "
        "accepted",
    )
    # a given exponent kx: every row is encoded the same in every batch;
    # blocks below the byte 0 take it, blocks above the largest scale saturate
    Xf = Xe.astype(np.float32).astype(np.float64)
    ok_kx = True
    for kx in (-9, -3, 0, 4, 12):
        for width, enc in ((8, encode_act_a), (16, encode_act_a16)):
            c_, s_, k_ = enc(Xf, kx)
            ok_kx &= mfa_encode(Xf, width, kx) == act_bytes_a(c_, s_, k_)
    check(
        ok_kx, "encoder: C++ and Python tensors differ for a given exponent kx"
    )
    print(
        "encoders with a given exponent: C++ and Python agree",
        "OK" if ok_kx else "FAILED",
    )
    mfa = [
        (w, b, sh, kind, 9000 + 100 * i + j)
        for i, (w, b, sh) in enumerate(
            (w, b, sh) for w in (4, 6, 8) for b in (8, 16, 32) for sh in SHAPES
        )
        for j, kind in enumerate(("encoded", "extreme", "random", "corners"))
    ]
    pool.run(mfa_task, mfa)
    pool.run(
        mfa16_task,
        [(w, b, sh, kind, seed + 50000) for w, b, sh, kind, seed in mfa],
    )
    pool.close()
    cases = 2 * 2 * len(mfa)
    print(
        f"{cases} operand sets and {a_cases} MF16-A value sets, "
        f"{'OK' if not harness.failures() else 'FAILED'} "
        f"({harness.failures()} failures)"
    )
    return harness.failures() != 0


if __name__ == "__main__":
    sys.exit(main())
