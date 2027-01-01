# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""BSMF byte format: encoder, decoder, exact integer value of every element,
layout checks.

Per tensor (rows x cols, blocks of b along cols), element width n in {4, 6, 8}:
  value(element) = (+/-) K[idx] * T[k_block] * Q[c_row] * t / 256
    K[idx]   integer node of the element lattice (idx = n-1 magnitude bits,
             sign in the top bit of the code)
    T[k]     16-entry integer table of the relative block code (4 bit):
             T[k] = round(256 * 2^(-q k / 60)), a range of q / 4 octaves
             (q: header, chosen per tensor)
    Q[c]     256-entry integer lattice of the row scale (8 bit)
    t        float32 tensor scale (header)
  The element lattice is K[g*R + j] = A[g] + j*D[g] with A[0] = 0,
  A[g+1] = A[g] + R*D[g] (H = 2^(n-1)/R ranges of R codes). Profile U:
  D[g] = 1 for g <= H/2 and 2 above; profile Q: D is a table of H bytes in the
  header.
  All three factors are integers, so a dot product of two BSMF rows is an
  exact integer sum.

Memory layout (little endian; the specification is the header of
include/mf/formats/bsmf.hpp):
  header   : 'BSMF', n, b, q (u8 each), 0, rows u32, cols u32, t f32,
             layout u8, profile u8, 0, 0, profile Q: D[0..H-1]
             (padded to 16)
  rowcode  : rows rounded up to a multiple of 32 bytes
  relcode  : nibbles, low first, in units of one byte (b = 16, 32) or two
             bytes (b = 8), [group][unit][row]; a unit is a chunk
             (b = 8, 16) or two chunks (b = 32)
  elements : groups of 32 rows, chunks of 32 elements (n dwords per row and
             chunk, little-endian bit stream, the sign in the top bit of a
             code):
             layout 0 (lane):  [group][chunk][row][dword]
             layout 1 (dword): [group][chunk][dword][row]
Usage: python3 bsmf_bytes.py selftest
"""
import struct, sys
import numpy as np
from mxref import mf_scale_nodes, aligned
from bsmf import rel_table, rel_codes, bsmf, finite_weights, row_floor
from schemes import block_ideal

SCALE = mf_scale_nodes().astype(np.int64)  # Q[c], 256 positive-or-zero integers
LAYOUT = {4: (4, 2), 6: (8, 4), 8: (16, 8)}  # H groups, R codes per group
LANE, DWORD = 0, 1  # the layouts of the elements
GROUP_ROWS, CHUNK = 32, 32


def element_table(n, steps=None):
    """Integer node K of every magnitude code of the element lattice of the
    steps D (profile U by default); n = 16 (MF16-U, H = 32, R = 1024) is not a
    BSMF width."""
    H, R = (32, 1024) if n == 16 else LAYOUT[n]
    D = (
        steps
        if steps is not None
        else [1 if g <= H // 2 else 2 for g in range(H)]
    )
    A = [0]
    for g in range(H - 1):
        A.append(A[g] + R * D[g])
    return np.array(
        [A[g] + j * D[g] for g in range(H) for j in range(R)], dtype=np.int64
    )


def geometry(n, b, rows, cols, profile=0):
    """Sizes and offsets of the regions of a tensor: a dict."""
    groups, chunks = -(-rows // GROUP_ROWS), -(-cols // CHUNK)
    unit_bytes = 2 if b == 8 else 1
    units = -(-chunks // 2) if b == 32 else chunks
    header = aligned(24 + (LAYOUT[n][0] if profile else 0))
    rowcode = header
    relcode = rowcode + groups * GROUP_ROWS
    elem = relcode + groups * units * GROUP_ROWS * unit_bytes
    return dict(
        groups=groups,
        chunks=chunks,
        unit_bytes=unit_bytes,
        units=units,
        header=header,
        rowcode=rowcode,
        relcode=relcode,
        elem=elem,
        size=elem + groups * chunks * GROUP_ROWS * n * 4,
    )


def pack_codes(code, n, layout):
    """The bytes of the elements of a code matrix (rows x cols, n-bit values)
    in the layout."""
    rows, cols = code.shape
    groups, chunks = -(-rows // GROUP_ROWS), -(-cols // CHUNK)
    padded = np.zeros((groups * GROUP_ROWS, chunks * CHUNK), np.uint64)
    padded[:rows, :cols] = code
    bits = np.stack([(padded >> t) & 1 for t in range(n)], axis=-1).reshape(
        groups * GROUP_ROWS, chunks, CHUNK * n
    )  # the stream of a chunk: element e at the bits e*n ..
    dwords = (
        (
            bits.reshape(groups * GROUP_ROWS, chunks, n, 32)
            << np.arange(32, dtype=np.uint64)
        )
        .sum(axis=-1)
        .astype("<u4")
    )  # row, chunk, dword
    d = dwords.reshape(groups, GROUP_ROWS, chunks, n)
    d = d.transpose(0, 2, 1, 3) if layout == LANE else d.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(d).tobytes()


def unpack_codes(data, off, n, rows, cols, layout):
    """The code matrix (rows x cols) of the elements at `off`."""
    groups, chunks = -(-rows // GROUP_ROWS), -(-cols // CHUNK)
    shape = (
        (groups, chunks, GROUP_ROWS, n)
        if layout == LANE
        else (groups, chunks, n, GROUP_ROWS)
    )
    d = (
        np.frombuffer(data, "<u4", int(np.prod(shape)), off)
        .reshape(shape)
        .astype(np.uint64)
    )
    d = (
        d.transpose(0, 2, 1, 3) if layout == LANE else d.transpose(0, 3, 1, 2)
    )  # group, row, chunk, dword
    bits = ((d[..., None] >> np.arange(32, dtype=np.uint64)) & 1).reshape(
        groups * GROUP_ROWS, chunks, CHUNK, n
    )
    code = (
        (bits << np.arange(n, dtype=np.uint64))
        .sum(axis=-1)
        .reshape(groups * GROUP_ROWS, chunks * CHUNK)
    )
    return code[:rows, :cols].astype(np.int64)


def pack_rel(k, b):
    """The bytes of the relative codes (rows x nb) in units of one or two
    bytes, [group][unit][row]."""
    rows, nb = k.shape
    g = geometry(4, b, rows, nb * b)
    groups, units, ub = g["groups"], g["units"], g["unit_bytes"]
    nibs = 2 * ub
    padded = np.zeros((groups * GROUP_ROWS, units * nibs), np.uint8)
    padded[:rows, :nb] = k
    nib = padded.reshape(groups * GROUP_ROWS, units, nibs)
    by = (nib[..., 0::2] | (nib[..., 1::2] << 4)).reshape(
        groups, GROUP_ROWS, units, ub
    )
    return np.ascontiguousarray(by.transpose(0, 2, 1, 3)).tobytes()


def unpack_rel(data, off, b, rows, cols):
    g = geometry(4, b, rows, cols)
    groups, units, ub = g["groups"], g["units"], g["unit_bytes"]
    by = (
        np.frombuffer(data, np.uint8, groups * units * GROUP_ROWS * ub, off)
        .reshape(groups, units, GROUP_ROWS, ub)
        .transpose(0, 2, 1, 3)
    )
    by = by.reshape(groups * GROUP_ROWS, units, ub)
    nib = np.stack([by & 15, by >> 4], axis=-1).reshape(
        groups * GROUP_ROWS, units * 2 * ub
    )
    return nib[:rows, : cols // b].astype(np.int64)


def encode(W, b, n, layout=LANE, steps=None):
    rows, cols = W.shape
    assert cols % b == 0 and b in (8, 16, 32)
    Kt = element_table(n, steps)
    top = Kt[-1]
    ideal = block_ideal(finite_weights(W), b) * 6.0 / top  # amax / K_top
    Rrow = row_floor(ideal.max(axis=1))
    t = np.float32(Rrow.max() / SCALE[-1])
    t64 = float(t)
    c_row = np.searchsorted(SCALE, Rrow / t64, side="left").clip(0, 255)
    Rhat = SCALE[c_row] * t64
    # the range of the tensor and the relative code that minimizes the squared
    # error of each block
    q, k = rel_codes(W, Kt.astype(float), b, Rhat, ideal)
    T = rel_table(q).astype(np.int64)
    S = (np.repeat(Rhat[:, None] * T[k] / 256.0, b, axis=1)).reshape(rows, cols)
    y = np.abs(W) / np.where(S > 0, S, 1.0)
    mid = (Kt[1:] + Kt[:-1]) / 2.0
    idx = np.searchsorted(mid, y, side="left")
    code = (idx | (np.where(np.signbit(W) & (W != 0), 1, 0) << (n - 1))).astype(
        np.int64
    )
    profile = 0 if steps is None else 1
    g = geometry(n, b, rows, cols, profile)
    hdr = (
        b"BSMF"
        + struct.pack(
            "<BBBxIIfBBxx", n, b, q, rows, cols, float(t), layout, profile
        )
        + (bytes(steps) if profile else b"")
    )
    out = bytearray(g["size"])
    out[: len(hdr)] = hdr
    out[g["rowcode"] : g["rowcode"] + rows] = c_row.astype(np.uint8).tobytes()
    rel = pack_rel(k.astype(np.uint8), b)
    out[g["relcode"] : g["relcode"] + len(rel)] = rel
    el = pack_codes(code.astype(np.uint64), n, layout)
    out[g["elem"] : g["elem"] + len(el)] = el
    return bytes(out)


def relayout(data, layout):
    """The tensor in another layout of the elements."""
    n, b = data[4], data[5]
    rows, cols = struct.unpack_from("<II", data, 8)
    profile = data[21]
    g = geometry(n, b, rows, cols, profile)
    code = unpack_codes(data, g["elem"], n, rows, cols, data[20])
    out = bytearray(data)
    out[20] = layout
    el = pack_codes(code.astype(np.uint64), n, layout)
    out[g["elem"] : g["elem"] + len(el)] = el
    return bytes(out)


def decode_int(data):
    """Returns (integer lattice values L, t) with element = L * t / 256, plus
    the header fields."""
    assert (
        data[:4] == b"BSMF"
        and 1 <= data[6] <= 32
        and data[7] == 0
        and data[20] in (0, 1)
        and data[21] in (0, 1)
        and data[22:24] == b"\0\0"
    )
    n, b, T = data[4], data[5], rel_table(data[6]).astype(np.int64)
    rows, cols = struct.unpack_from("<II", data, 8)
    (t,) = struct.unpack_from("<f", data, 16)
    layout, profile = data[20], data[21]
    g = geometry(n, b, rows, cols, profile)
    steps = list(data[24 : 24 + LAYOUT[n][0]]) if profile else None
    c_row = np.frombuffer(data, np.uint8, rows, g["rowcode"]).astype(np.int64)
    k = unpack_rel(data, g["relcode"], b, rows, cols)
    code = unpack_codes(data, g["elem"], n, rows, cols, layout)
    Kt = element_table(n, steps)
    L = np.empty((rows, cols), np.int64)
    mag = code & ((1 << (n - 1)) - 1)
    neg = code >> (n - 1)
    val = Kt[mag] * np.repeat(T[k], b, axis=1) * SCALE[c_row][:, None]
    L = np.where(neg == 1, -val, val)
    return L, float(t), n, b, rows, cols, len(data)


def decode(data):
    L, t, *_ = decode_int(data)
    return L * (t / 256.0)


def error(data, W):
    """The squared error of the encoding `data` against the weights W."""
    return float(((decode(data).astype(np.float64) - W) ** 2).sum())


def same_quality(got, want, W, rel=1e-3):
    """Whether the tensor `got` encodes W as well as the reference encoding
    `want`, and returns the reason when it does not (else None).

    The two must have the same header but the range q, and the same tensor scale
    and steps. The row codes are the encoder's choice within two steps of the
    reference's rule (the smallest scale that holds the largest block of the
    row), like the relative codes and the elements: `got` must decode, and its
    squared error must not exceed that of `want` by more than the fraction
    `rel`, or by a rounding of the energy of W."""
    if not isinstance(got, bytes) or len(got) != len(want):
        return "not a tensor of the size of the reference"
    n, b = want[4], want[5]
    rows, cols = struct.unpack_from("<II", want, 8)
    g = geometry(n, b, rows, cols, want[21])
    if got[:6] != want[:6] or got[7:g["rowcode"]] != want[7:g["rowcode"]]:
        return "the header differs"
    if not 3 <= got[6] <= 16:
        return "the range q is outside 3 .. 16"
    rc = slice(g["rowcode"], g["rowcode"] + rows)
    moved = np.abs(
        np.frombuffer(got[rc], np.uint8).astype(int)
        - np.frombuffer(want[rc], np.uint8).astype(int)
    )
    if moved.size and moved.max() > 2:
        return "a row code is more than two steps from the reference's"
    try:
        e_got, e_want = error(got, W), error(want, W)
    except AssertionError:
        return "the tensor does not decode"
    if e_got > e_want * (1 + rel) + 1e-9 * float((W * W).sum()):
        return f"the squared error {e_got:.6g} exceeds the reference {e_want:.6g}"
    return None


def selftest():
    rng = np.random.default_rng(2)
    ok = True

    def check(c, msg):
        nonlocal ok
        if not c:
            ok = False
        print(("ok   " if c else "FAIL ") + msg)

    check(
        list(element_table(4)) == [0, 1, 2, 3, 4, 5, 6, 8],
        "MF4 element table 0,1,2,3,4,5,6,8",
    )
    check(
        list(element_table(6))
        == [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            22,
            24,
            26,
            28,
            30,
            32,
            34,
            36,
            38,
            40,
            42,
        ],
        "MF6 element table: 21 steps of 1 then 2 (Kmax 42)",
    )
    check(
        int(element_table(8)[-1]) == 182
        and int(element_table(8)[127] - element_table(8)[126]) == 2,
        "MF8 element table: Kmax 182, last step 2",
    )
    check(
        list(element_table(4, [1, 2, 3, 4])) == [0, 1, 2, 4, 6, 9, 12, 16],
        "profile Q, MF4 steps 1,2,3,4: K = 0 1 2 4 6 9 12 16",
    )
    check(
        len(SCALE) == 256 and SCALE[0] == 0 and np.all(np.diff(SCALE) > 0),
        "row-scale lattice: 256 strictly increasing integers",
    )
    check(
        list(rel_table(12))
        == [
            256,
            223,
            194,
            169,
            147,
            128,
            111,
            97,
            84,
            74,
            64,
            56,
            49,
            42,
            37,
            32,
        ]
        and all(
            rel_table(q)[0] == 256 and rel_table(q)[15] >= 1
            for q in range(1, 33)
        ),
        "relative code table: q = 12 (3 octaves) 256, 223, ..., 32; "
        "T[0] = 256 and T[15] >= 1 for q = 1..32",
    )
    # hand-computed block: [8, 1, 2, 3, 4, 5, 6, 6.9] -> K top 8, scale 1
    # -> elements [8, 1, 2, 3, 4, 5, 6, 6]
    # (6.9 lies below the midpoint 7 of 6 and 8)
    W = np.zeros((1, 16))
    W[0, :8] = [8, 1, 2, 3, 4, 5, 6, 6.9]
    W[0, 8:] = [-8, 0, 0, 0, 0, 0, 0, 0]
    d = decode(encode(W, 8, 4))
    check(
        np.allclose(d[0, :8], [8, 1, 2, 3, 4, 5, 6, 6])
        and abs(d[0, 8] + 8) < 1e-6,
        "hand-computed block of 8: [8,1,2,3,4,5,6,6.9] -> [8,1,2,3,4,5,6,6], "
        "-8 -> -8",
    )
    for n, b in ((4, 8), (4, 16), (6, 16), (8, 16), (8, 32)):
        W = rng.laplace(size=(48, 256)) * np.exp(rng.normal(0, 0.5, (48, 1)))
        by = encode(W, b, n)
        sim = bsmf(W, element_table(n).astype(float), b, n)[0]
        dec = decode(by)
        rel = np.max(np.abs(dec - sim) / np.maximum(np.abs(sim), 1e-30))
        check(
            np.allclose(dec, sim, rtol=1e-6, atol=0),
            f"n={n} b={b}: bytes -> value equals the float model "
            f"(max rel diff {rel:.1e})",
        )
        L, t, nn, bb, rows, cols, size = decode_int(by)
        g = geometry(n, b, rows, cols)
        check(
            size == g["size"]
            and all(
                g[k] % 16 == 0 for k in ("header", "rowcode", "relcode", "elem")
            ),
            f"n={n} b={b}: size {size} = header + rowcodes + relcodes + "
            "elements, regions multiples of 16",
        )
        check(
            np.array_equal(decode_int(relayout(by, DWORD))[0], L)
            and relayout(relayout(by, DWORD), LANE) == by,
            f"n={n} b={b}: the layout dword holds the same values, and "
            "relayout is its own inverse",
        )
    # profile Q: the lattice of the steps is the lattice of the codes
    Wq = rng.laplace(size=(40, 128))
    steps = [1, 2, 3, 5]
    byq = encode(Wq, 16, 4, DWORD, steps)
    simq = bsmf(Wq, element_table(4, steps).astype(float), 16, 4)[0]
    check(
        byq[21] == 1
        and list(byq[24:28]) == steps
        and np.allclose(decode(byq), simq, rtol=1e-6, atol=0),
        "profile Q: the header holds the steps, and the tensor equals the "
        "float model of that lattice",
    )
    # zero rows and an all-zero tensor encode as zero codes; NaN and
    # infinities are rejected
    Z = np.zeros((3, 64))
    Z[1] = rng.laplace(size=64)
    check(
        np.array_equal(decode(encode(Z, 16, 6))[[0, 2]], np.zeros((2, 64)))
        and np.array_equal(
            decode(encode(np.zeros((2, 32)), 8, 4)), np.zeros((2, 32))
        ),
        "zero rows and an all-zero tensor decode to zero",
    )

    def rejects(x):
        try:
            encode(x, 8, 4)
        except ValueError:
            return True
        return False

    bad = np.ones((2, 32))
    bad_nan, bad_inf = bad.copy(), bad.copy()
    bad_nan[1, 3] = np.nan
    bad_inf[0, 7] = -np.inf
    check(
        rejects(bad_nan) and rejects(bad_inf),
        "NaN and infinite weights are rejected",
    )
    # row-by-row exact integer dot product equals the float dot of the decoded
    # values
    W1 = rng.laplace(size=(4, 256))
    W2 = rng.laplace(size=(4, 256))
    L1, t1, *_ = decode_int(encode(W1, 8, 4))
    L2, t2, *_ = decode_int(encode(W2, 8, 4))
    exact = (L1.astype(object) * L2.astype(object)).sum(
        axis=1
    )  # Python ints, no rounding
    check(
        np.allclose(
            exact.astype(np.float64) * (t1 / 256) * (t2 / 256),
            (decode(encode(W1, 8, 4)) * decode(encode(W2, 8, 4))).sum(axis=1),
            rtol=1e-12,
        )
        and max(abs(int(v)) for v in exact) < 2**63,
        "integer dot product of two BSMF4 rows equals the float dot of the "
        "decoded rows; the row sums fit 64 bits",
    )
    print("ALL OK" if ok else "FAILURES")
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "selftest":
        print(__doc__)
        sys.exit(2)
    sys.exit(0 if selftest() else 1)
