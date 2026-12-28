# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""BSMF CPU kernels against exact Python integer arithmetic: exact results acc Q (128 bit), MF16 output codes, and the rounding itself.
Weights: BSMF bytes from paper/scripts/bsmf_bytes.py, with the range q of the relative code chosen by the encoder or set to any q of the format (the C++ table T of
every q is checked against its definition); activations: MF8 codes with a static power-of-two scale (header 'MFAC').
MF8-A activations (a scale byte 8 x + i per block of 32: mu = 8 + i, x = 0..15) are tested with every scale code, the reference encoder and the static-equals-A identity.
MF16-A outputs (a scale byte per block of 32 output features of a token, see bsmf/mf16.hpp) are checked against an independent exact reference (Fractions, linear search of the scale
byte): the scale rule at its boundaries, the division rounding, the block encoder, and the kernels (fast and scalar) with their codes, scale bytes, padding and the static identity.
Usage (repository root): python3 tests/t_bsmf.py   (CXX selects the compiler; BSMF_CXXFLAGS="-DBSMF_MUTATE_A_GT" builds the kernels with a mutated scale rule, the test must fail; the other
switches of the mutation experiments, BSMF_MUTATE_A_MU and BSMF_MUTATE_D16, are described in the Makefile, target mutate-bsmf)"""
import atexit, ctypes, shutil, subprocess, sys, os, struct, random, tempfile
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "paper", "scripts"))
from bsmf_bytes import encode, decode_int, element_table
tmp = tempfile.mkdtemp(prefix="bsmf_"); atexit.register(shutil.rmtree, tmp, True)
so = os.path.join(tmp, "libbsmf.so")
subprocess.check_call([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", *os.environ.get("BSMF_CXXFLAGS", "").split(), os.path.join(os.path.dirname(__file__), "bsmf_capi.cpp"), "-o", so])
lib = ctypes.CDLL(so)
lib.bsmf_gemm.argtypes = lib.bsmf_gemm_ref.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int] + [ctypes.c_void_p] * 3
lib.mfa_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]; lib.mfa_encode.restype = ctypes.c_int
lib.bsmf_round_mf16.argtypes = [ctypes.c_int64, ctypes.c_uint64, ctypes.c_int]; lib.bsmf_round_mf16.restype = ctypes.c_uint16
lib.bsmf_round_mf16_div.argtypes = [ctypes.c_int64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint32]; lib.bsmf_round_mf16_div.restype = ctypes.c_uint16
lib.bsmf_mf16a_need.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]; lib.bsmf_mf16a_need.restype = ctypes.c_uint32
lib.bsmf_mf16a_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.bsmf_gemm_a.argtypes = lib.bsmf_gemm_a_ref.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int] + [ctypes.c_void_p] * 4
lib.bsmf_rel_table.argtypes = [ctypes.c_int, ctypes.c_void_p]
SHAPES = ((5, 3, 64), (16, 7, 256), (3, 1, 96), (33, 5, 160), (2, 40, 544), (71, 3, 96), (32, 2, 64), (97, 1, 32),
          (130, 3, 64), (161, 5, 96), (260, 2, 32))      # M >= 128: more than four groups of 32 rows, a partial group and a partial 128-row tile
K8 = element_table(8)                                         # MF8-U lattice integers by magnitude index
KNEE, TOP = 17408, 32767
KMAX = 48126                                                  # K16 of the top node of MF16-U

def act_bytes(codes, kx):
    """Activation tensor bytes from an (N, K) array of MF8 codes."""
    n, k = codes.shape; st = (k + 15) // 16 * 16
    body = np.zeros((n, st), np.uint8); body[:, :k] = codes
    return b"MFAC" + struct.pack("<BBhII", 8, 0, kx, n, k) + body.tobytes()

def quantize_act(X, kx):
    """Nearest MF8 node (ties toward zero, saturating) of X / 2^(kx - 5)."""
    y = np.abs(X) / 2.0 ** (kx - 5); mid = (K8[1:] + K8[:-1]) / 2; m = np.searchsorted(mid, y, side="left")
    return (m | np.where(np.signbit(X) & (m > 0), 128, 0)).astype(np.uint8)

def act_bytes_a(codes, scales, kx):
    """MF8-A activation tensor bytes from (N, K) codes and (N, K / 32) scale bytes."""
    n, k = codes.shape; st = (k + 15) // 16 * 16; sst = (k // 32 + 15) // 16 * 16
    body = np.zeros((n, st), np.uint8); body[:, :k] = codes; sb = np.zeros((n, sst), np.uint8); sb[:, :k // 32] = scales
    return b"MFAC" + struct.pack("<BBhII", 8, 1, kx, n, k) + body.tobytes() + sb.tobytes()

def mm_of(byte): return (8 + (int(byte) & 7)) << ((int(byte) >> 3) & 15)

def encode_act_a(X):
    """Reference encoder of MF8-A: the smallest mu 2^x (mu 8..15) not below amax 32 / (182 2^kx) per block of 32, kx puts the smallest nonzero block at x = 0, x clamped to 0..15,
    zero blocks byte 0; elements to the nearest MF8-U node (ties toward the smaller magnitude), y = |v| 32 / (mu 2^(x + kx))."""
    n, k = X.shape; Xb = np.abs(X).reshape(n, k // 32, 32); q = Xb.max(axis=2) * 32.0 / 182.0
    nz = q[q > 0]; kx = 0
    if nz.size:
        f, e = np.frexp(nz.min() / 8.0); kx = int(e - 1 if f == 0.5 else e)
    sc = np.zeros(q.shape, np.uint8); mu_x = np.ones(q.shape)
    for i in range(n):
        for j in range(q.shape[1]):
            mu, xe = 8, 0
            if q[i, j] > 0:
                r = np.ldexp(q[i, j], -kx)
                if r > 8:
                    _, e = np.frexp(r); xe = max(0, int(e) - 4); mu = int(np.ceil(np.ldexp(r, -xe)))
                    if mu > 15: mu, xe = 8, xe + 1
                    mu = max(mu, 8)
                    if xe > 15: xe, mu = 15, 15
            sc[i, j] = 8 * xe + (mu - 8); mu_x[i, j] = np.ldexp(float(mu), xe + kx)
    y = np.abs(X).reshape(n, k // 32, 32) * 32.0 / mu_x[:, :, None]; mid = (K8[1:] + K8[:-1]) / 2.0
    m = np.searchsorted(mid, y, side="left"); codes = (m | np.where((X.reshape(n, k // 32, 32) < 0) & (m > 0), 128, 0)).astype(np.uint8).reshape(n, k)
    return codes, sc, kx

def k16(m): return m if m <= KNEE else 2 * m - KNEE

def ref_round_r(r, neg):
    """MF16-U code of the nearest node to the position r >= 0 (a Fraction), by exact comparison of the neighbours (ties toward the smaller magnitude)."""
    est = r if r <= KNEE else Fraction(KNEE, 2) + r / 2         # magnitude index at which K(m) = r
    c = int(est); cands = [m for m in (c - 1, c, c + 1, c + 2) if 0 <= m <= TOP]
    best = min(cands, key=lambda m: (abs(r - k16(m)), m)) if r <= k16(TOP) else TOP
    return 0 if best == 0 else best | (0x8000 if neg else 0)

def ref_round(num, E):
    """MF16-U code of the nearest node to num 2^E."""
    return ref_round_r(Fraction(abs(num)) * Fraction(2) ** E, num < 0)

def a_scale_ref(rs):
    """MF16-A scale byte of a block with the positions rs (Fractions, N_j 2^E): the smallest c = 8 x + i, s = (8 + i) 2^x, with s Kmax / 8 >= max |r|; 0 for a zero block, 127 if none suffices."""
    mx = max((abs(r) for r in rs), default=Fraction(0))
    if mx == 0: return 0
    for c in range(128):
        if Fraction((8 + (c & 7)) << (c >> 3)) * KMAX / 8 >= mx: return c
    return 127

def a_encode_ref(R):
    """MF16-A encoding of an (M, N) object array of positions r = N_j 2^E: codes (N, ystride) and scale bytes (N, sstride), absent elements and padding zero."""
    M, N = R.shape; ys = (M * 2 + 15) // 16 * 8; ss = ((M + 31) // 32 + 15) // 16 * 16
    codes = np.zeros((N, ys), np.uint16); scales = np.zeros((N, ss), np.uint8)
    for n in range(N):
        for b in range((M + 31) // 32):
            rs = [R[m, n] for m in range(32 * b, min(M, 32 * b + 32))]; c = a_scale_ref(rs); scales[n, b] = c
            s = Fraction((8 + (c & 7)) << (c >> 3))
            for m in range(32 * b, min(M, 32 * b + 32)): codes[n, m] = ref_round_r(abs(R[m, n]) * 8 / s, R[m, n] < 0)
    return codes, scales

def to_i128(hi, lo): return (int(hi) << 64) | int(lo)

rng = np.random.default_rng(4); pr = random.Random(5); cases = fails = 0
def check(c, msg):
    global fails
    if not c: fails += 1; print("FAIL", msg)
def with_q(a, q): return a[:6] + bytes([q]) + a[7:]               # the same tensor with another range q of the relative code (header byte 6)

# ---- the table T of the relative code: C++ against the definition T[k] = round(256 * 2^(-q k / 60)) for every range q of the format
tq = np.zeros(16, np.int32); ok_t = True
for q in range(1, 33):
    lib.bsmf_rel_table(q, tq.ctypes.data); ok_t &= tq.tolist() == [round(256 * 2 ** (-q * k / 60)) for k in range(16)]
check(ok_t, "relative code table: C++ and the definition differ"); print("relative code tables, q = 1..32:", "OK" if ok_t else "FAILED")

# ---- the rounding: random values, ties, knee, top, zero, signs, extreme exponents
def rnd(num, E): return lib.bsmf_round_mf16(num >> 64, num & (2 ** 64 - 1), E)       # two's complement halves of the 128-bit value
vals = []
for _ in range(20000):
    bits = int(rng.integers(1, 83)); num = int(rng.integers(0, 2 ** min(bits, 62))) << max(bits - 62, 0) | int(rng.integers(0, 2 ** min(bits, 20)))
    vals.append((num * (1 if rng.random() < .5 else -1), int(rng.integers(-110, 30))))
for m in list(range(0, 40)) + [KNEE - 2, KNEE - 1, KNEE, KNEE + 1, KNEE + 2, TOP - 2, TOP - 1, TOP, TOP + 1, TOP + 5]:      # ties and neighbours of every kind of node
    for s in (1, 3, 17, 40):
        for d in (-1, 0, 1):
            mid2 = (k16(m) + k16(m + 1)) if m < TOP else 2 * k16(TOP)         # twice the midpoint to the next node
            for sign in (1, -1): vals.append((sign * (mid2 * 2 ** (s - 1) + d), -s))
vals += [(0, 0), (0, -5), (1, -300), (-1, -300), (1, 300), (-1, 300), (2 ** 82, -100), (2 ** 82, 60), (2 ** 82 - 1, -134), (1, -1), (1, 0), (3, -1), (-3, -1)]
bad = [(n, e, rnd(n, e), ref_round(n, e)) for n, e in vals if rnd(n, e) != ref_round(n, e)]
check(not bad, f"round_mf16 differs from the exact reference in {len(bad)} of {len(vals)} cases, e.g. {bad[:3]}")
print(f"round_mf16: {len(vals)} values, {'OK' if not bad else 'FAILED'}")

# ---- MF16-A: rounding of num 2^E / mu (exact division), the scale rule at its boundaries, the block encoder
def rnd_div(num, E, mu): return lib.bsmf_round_mf16_div(num >> 64, num & (2 ** 64 - 1), E, mu)
def need(P, e3): return lib.bsmf_mf16a_need(P >> 64, P & (2 ** 64 - 1), e3)
a_cases = 0
dv = []
for _ in range(30000):
    bits = int(rng.integers(1, 83)); num = int(rng.integers(0, 2 ** min(bits, 62))) << max(bits - 62, 0) | int(rng.integers(0, 2 ** min(bits, 20)))
    dv.append((num * (1 if rng.random() < .5 else -1), int(rng.integers(-110, 40)), int(rng.integers(8, 16))))
for mu in range(8, 16):                                                 # ties and their neighbours: the position is the midpoint of two nodes, +- one unit
    for m in list(range(0, 40)) + [KNEE - 2, KNEE - 1, KNEE, KNEE + 1, KNEE + 2, TOP - 2, TOP - 1, TOP, TOP + 1, TOP + 5]:
        for s in (1, 2, 3, 5, 17, 40, 70):
            mid2 = (k16(m) + k16(m + 1)) if m < TOP else 2 * k16(TOP)
            for d in (-1, 0, 1):
                for sign in (1, -1): dv.append((sign * (mid2 * mu * 2 ** (s - 1) + d), -s, mu))
    for k in (mu, 2 * mu, 3 * mu, KNEE * mu, (KNEE + 1) * mu, (KNEE + 2) * mu, 2 ** 21 * mu, 2 ** 21 * mu - 1, 2 ** 21):   # exact multiples of mu and the range limit of the division
        for e in (0, -1, -2, -9, 3): dv += [(k, e, mu), (k + 1, e, mu), (-k, e, mu), (k - 1, e, mu)]
dv += [(0, 0, 8), (0, -5, 15), (1, -300, 9), (1, 300, 9), (-1, 300, 15), (2 ** 106, -100, 15), (2 ** 106, 60, 8), (2 ** 106 - 1, -134, 11), (1, -127, 8), (1, -128, 8), (2 ** 106, -127, 8), (3, -1, 8), (-3, -1, 8)]
bad = [(n, e, mu, rnd_div(n, e, mu), ref_round_r(Fraction(abs(n)) * Fraction(2) ** e / mu, n < 0)) for n, e, mu in dv if rnd_div(n, e, mu) != ref_round_r(Fraction(abs(n)) * Fraction(2) ** e / mu, n < 0)]
check(not bad, f"round_mf16_div differs from the exact reference in {len(bad)} of {len(dv)} cases, e.g. {bad[:3]}")
bad = [(n, e) for n, e, _ in dv[:3000] if rnd_div(n, e, 8) != rnd(n, e - 3)]
check(not bad, f"round_mf16_div with mu = 8 differs from round_mf16 (static): {bad[:3]}")
print(f"round_mf16_div: {len(dv)} values, {'OK' if not bad else 'FAILED'}"); a_cases += len(dv)

nd = []                                                                 # scale rule: P 2^e3 against s Kmax = (8 + i) 2^x Kmax, exactly at the boundary and one unit of P either side
for e3 in list(range(-46, 8)) + [-127, -128, -130, -200, 20, 40, 100]:
    for x in (0, 1, 2, 3, 7, 14, 15):
        for i in range(8):
            T = KMAX * (8 + i) * 2 ** x                                 # the largest P 2^e3 that the scale (i, x) holds
            if e3 > 0 and T % (1 << e3): continue                       # the boundary must be a multiple of the unit of P 2^e3
            P = T << -e3 if e3 <= 0 else T >> e3
            for d in (-2, -1, 0, 1, 2):
                if 0 <= P + d < 2 ** 108: nd.append((P + d, e3))
for c in range(128):                                                    # also the first scales around every byte: P 2^e3 = s Kmax with E = -20 (e3 = -17)
    T = KMAX * (8 + (c & 7)) * 2 ** (c >> 3)
    for d in (-1, 0, 1): nd.append((T * 2 ** 17 + d, -17))
for _ in range(30000):
    nd.append((int(rng.integers(0, 2 ** 62)) << int(rng.integers(0, 46)) | int(rng.integers(0, 2 ** 30)), int(rng.integers(-150, 70))))
nd += [(0, 0), (0, -50), (0, 40), (1, -200), (1, 0), (1, 35), (1, 34), (2 ** 106, 0), (2 ** 106, -100), (2 ** 106, -72), (2 ** 106, -71), (2 ** 107 - 1, -127), (3, -1)]
bad = [(P, e3, need(P, e3), a_scale_ref([Fraction(P) * Fraction(2) ** (e3 - 3)])) for P, e3 in nd if need(P, e3) != a_scale_ref([Fraction(P) * Fraction(2) ** (e3 - 3)])]
check(not bad, f"mf16a_need differs from the exact reference in {len(bad)} of {len(nd)} cases, e.g. {bad[:3]}")
print(f"MF16-A scale rule: {len(nd)} values, {'OK' if not bad else 'FAILED'}"); a_cases += len(nd)

def encode_c(num, E):
    M, N = num.shape; ys = (M * 2 + 15) // 16 * 8; ss = ((M + 31) // 32 + 15) // 16 * 16
    hi = np.array([[v >> 64 for v in row] for row in num], dtype=np.int64); lo = np.array([[v & (2 ** 64 - 1) for v in row] for row in num], dtype=np.uint64)
    cd = np.full(N * ys, 0xABCD, np.uint16); sc = np.full(N * ss, 0xAB, np.uint8)
    assert lib.bsmf_mf16a_encode(hi.ctypes.data, lo.ctypes.data, M, N, E, cd.ctypes.data, sc.ctypes.data) == 0
    return cd.reshape(N, ys), sc.reshape(N, ss)
def block_nums(M, N, E, kind):
    """Exact values N_j for the block encoder: random, zero blocks, mixed signs, exact scale boundaries, ties of the elements, saturation."""
    num = np.zeros((M, N), dtype=object)
    for n in range(N):
        for b in range((M + 31) // 32):
            lo_, hi_ = 32 * b, min(M, 32 * b + 32); k = kind if kind != "mixed" else ("zero", "rand", "bound", "tie", "sat", "small")[int(rng.integers(0, 6))]
            c = int(rng.integers(0, 128)); s = (8 + (c & 7)) << (c >> 3); T = Fraction(s * KMAX, 8)       # positions below T are held by the scale c
            if k == "zero": continue
            for m in range(lo_, hi_):
                bits = int(rng.integers(1, 60)); v = int(rng.integers(0, 2 ** bits)); num[m, n] = v * (1 if rng.random() < .5 else -1)
            if k == "small":
                for m in range(lo_, hi_): num[m, n] = int(rng.integers(-3, 4))
            if k in ("bound", "sat", "tie"):
                # one element exactly at the threshold of the byte c (or one unit of N above / below it), the others below it
                unit = Fraction(2) ** E                                                          # a position of N = 1
                Nb = T / unit                                                                    # the value of N at the threshold; only if it is an integer
                if Nb.denominator != 1 or Nb > 2 ** 106: continue
                Nb = int(Nb); d = (-1, 0, 1)[int(rng.integers(0, 3))] if k == "bound" else (0 if k == "tie" else 3)
                hi_idx = int(rng.integers(lo_, hi_)); num[hi_idx, n] = (Nb + d) * (1 if rng.random() < .5 else -1)
                for m in range(lo_, hi_):
                    if m != hi_idx: num[m, n] = pr.randint(0, Nb) * (1 if rng.random() < .5 else -1)
                if k == "tie":                                                                   # elements at the midpoints of nodes under the scale
                    for m in range(lo_, hi_):
                        if m == hi_idx: continue
                        mm = int(rng.integers(0, TOP)); y2 = k16(mm) + k16(mm + 1)                   # twice the midpoint
                        v = Fraction(y2 * s, 16) / unit                                              # N with N 2^E 8 / s = y2 / 2
                        if v.denominator == 1 and abs(v) <= Nb: num[m, n] = int(v) * (1 if rng.random() < .5 else -1)
    return num
Rref = lambda num, E: np.array([[Fraction(int(v)) * Fraction(2) ** E for v in row] for row in num], dtype=object)
ok_all = True
for kind in ("rand", "zero", "mixed", "bound", "sat", "tie", "small"):
    for E in (-120, -61, -30, -13, -6, -3, 0, 5, 20):
        for (M, N) in ((1, 2), (5, 1), (31, 2), (32, 3), (33, 2), (64, 1), (70, 2), (97, 1)):
            if kind == "tie" and E > -3: continue
            num = block_nums(M, N, E, kind); cd, sc = encode_c(num, E); wc, ws = a_encode_ref(Rref(num, E))
            ok = (cd == wc).all() and (sc == ws).all(); ok_all &= ok; a_cases += 1
            check(ok, f"MF16-A block encoder {kind} E={E} {M}x{N}: differs from the exact reference")
print(f"MF16-A block encoder: {'OK' if ok_all else 'FAILED'}")

# ---- the kernels
def run(fn, a, x, ko):
    M, N = decode_int(a)[4], struct.unpack_from("<I", x, 8)[0]
    hi = np.empty(M * N, np.int64); lo = np.empty(M * N, np.uint64); cd = np.empty(M * N, np.uint16)
    assert fn(a, len(a), x, len(x), ko, hi.ctypes.data, lo.ctypes.data, cd.ctypes.data) == 0
    return np.array([to_i128(h, l) for h, l in zip(hi, lo)], dtype=object).reshape(M, N), cd.reshape(M, N)

def mt_E(t, kx, ko):
    import math
    f, ex = math.frexp(abs(float(np.float32(t)))); return int(math.ldexp(f, 24)) * (-1 if t < 0 else 1), ex - 24 + kx - ko
def run_a(fn, a, x, ko):
    M, N = decode_int(a)[4], struct.unpack_from("<I", x, 8)[0]; ys = (M * 2 + 15) // 16 * 8; ss = ((M + 31) // 32 + 15) // 16 * 16
    hi = np.empty(M * N, np.int64); lo = np.empty(M * N, np.uint64); cd = np.full(N * ys, 0xABCD, np.uint16); sc = np.full(N * ss, 0xAB, np.uint8)
    assert fn(a, len(a), x, len(x), ko, hi.ctypes.data, lo.ctypes.data, cd.ctypes.data, sc.ctypes.data) == 0
    return np.array([to_i128(h, l) for h, l in zip(hi, lo)], dtype=object).reshape(M, N), cd.reshape(N, ys), sc.reshape(N, ss)
def check_a(tag, a, xb, want, t, kx, ko):
    """MF16-A kernels (fast, reference) against the exact reference: codes, scale bytes, padding; and the static identity at an output scale that puts every block in the static range."""
    global cases
    M, N = want.shape; mt, E = mt_E(t, kx, ko)
    wc, ws = a_encode_ref(Rref(want * mt, E))
    for fa, name in ((lib.bsmf_gemm_a, "fast"), (lib.bsmf_gemm_a_ref, "reference")):
        got, cd, sc = run_a(fa, a, xb, ko)
        check((got == want).all() and (cd == wc).all() and (sc == ws).all(), f"MF16-A {name} {tag}: exact results, codes or scale bytes differ")
    mx = max((abs(int(v) * mt) for v in want.flat), default=0); ko2 = ko + E - (14 - mx.bit_length()) if mx else ko   # E2 = 14 - bit_length: |N| 2^E2 < 2^14
    if mx: check(mt_E(t, kx, ko2)[1] == 14 - mx.bit_length(), f"{tag}: output scale for the static identity")
    got, cd, sc = run_a(lib.bsmf_gemm_a, a, xb, ko2); _, cs = run(lib.bsmf_gemm, a, xb, ko2)
    check((sc[:, :(M + 31) // 32] == 0).all() and (cd[:, :M] == cs.T).all() and (cd[:, M:] == 0).all(), f"MF16-A {tag}: static identity (all scale bytes 0 = the static codes) fails")
    cases += 1

for w in (4, 6, 8):
    for b in (8, 16, 32):
        for (M, N, K) in SHAPES:
            if K % b: continue
            for kind in ("laplace", "extreme", "random"):
                kx = int(rng.integers(-3, 4)); ko = int(rng.integers(-4, 5))
                if kind == "laplace":
                    A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, .7, (M, 1))); X = quantize_act(rng.laplace(size=(N, K)) * 182 / 5 * 2.0 ** (kx - 5), kx)
                elif kind == "extreme":                          # every weight and activation at the top node, rows with very different scales
                    A = np.sign(rng.standard_normal((M, K))) * np.exp(rng.normal(0, 3, (M, 1))); X = (127 | (rng.integers(0, 2, (N, K)) << 7)).astype(np.uint8)
                else:                                            # any activation code
                    A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, .7, (M, 1))); X = rng.integers(0, 256, (N, K)).astype(np.uint8)
                a = encode(A, b, w) if kind == "laplace" else with_q(encode(A, b, w), int(rng.integers(1, 33)))       # the range of the encoder, or any range
                xb = act_bytes(X, kx)
                Lw = decode_int(a)[0].astype(object); t = decode_int(a)[1]
                Kx = np.array([[int(K8[c & 127]) * (-1 if c & 128 else 1) for c in row] for row in X], dtype=object)
                want = np.array([[int((Lw[i] * Kx[j]).sum()) for j in range(N)] for i in range(M)], dtype=object)
                tf = Fraction(float(np.float32(t)))
                for fn, name in ((lib.bsmf_gemm, "fast"), (lib.bsmf_gemm_ref, "reference")):
                    got, cd = run(fn, a, xb, ko)
                    check((got == want).all(), f"{name} w={w} b={b} {M}x{N}x{K} {kind}: exact result differs")
                    # MF16 codes: value = exact * t / 256 * 2^(kx - 5), position in units of 2^(ko - 13): times 2^(13 - ko)
                    ok = True
                    for i in range(M):
                        for j in range(N):
                            r = Fraction(int(want[i, j])) * tf / 256 * Fraction(2) ** (kx - 5 + 13 - ko)
                            n_, d_ = r.numerator, r.denominator       # r = n_ / d_ with d_ a power of two
                            e_ = -(d_.bit_length() - 1)
                            ok &= int(cd[i, j]) == ref_round(n_, e_)
                    check(ok, f"{name} w={w} b={b} {M}x{N}x{K} {kind}: MF16 codes differ")
                check_a(f"static w={w} b={b} {M}x{N}x{K} {kind}", a, xb, want, t, kx, ko)
                cases += 1

# ---- MF8-A: the reference encoder against the C++ one, then the kernels with every kind of scale byte
Xe = rng.laplace(size=(5, 160)) * np.exp(rng.normal(0, 1.5, (5, 5)).repeat(32, axis=1)); Xe[2, 32:64] = 0; Xe[3, :32] *= 1e-3
codes, sc, kxe = encode_act_a(Xe); cb = ctypes.create_string_buffer(16 + 5 * 160 + 5 * 16 + 64)
nb_ = lib.mfa_encode(Xe.ctypes.data, 5, 160, ctypes.addressof(cb), ctypes.sizeof(cb)); want_b = act_bytes_a(codes, sc, kxe)
check(nb_ == len(want_b) and cb.raw[:nb_] == want_b, "encoder: C++ and Python MF8-A tensors differ")
check(int(sc.max()) < 128 and kxe == struct.unpack_from("<h", want_b, 6)[0], "encoder: scale byte range")
print("MF8-A encoder: C++ and Python agree", "OK" if nb_ == len(want_b) and cb.raw[:nb_] == want_b else "FAILED")
small = ctypes.create_string_buffer(16)                       # a buffer that is too small is refused
check(lib.mfa_encode(Xe.ctypes.data, 5, 160, ctypes.addressof(small), ctypes.sizeof(small)) == -1, "encoder: output buffer size ignored")
for w in (4, 6, 8):
    for b in (8, 16, 32):
        for (M, N, K) in SHAPES:
            for kind in ("encoded", "extreme", "random", "corners"):
                kx = int(rng.integers(-3, 4)); ko = int(rng.integers(-4, 5))
                if kind == "encoded":
                    A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, .7, (M, 1))); Xf = rng.laplace(size=(N, K)) * np.exp(rng.normal(0, 1.2, (N, K // 32)).repeat(32, axis=1)); X, SC, kx = encode_act_a(Xf)
                elif kind == "extreme":                          # every element at the top node, the largest scale byte (x = 15, mu = 15), top weights
                    A = np.sign(rng.standard_normal((M, K))) * np.exp(rng.normal(0, 3, (M, 1))); X = (127 | (rng.integers(0, 2, (N, K)) << 7)).astype(np.uint8); SC = np.full((N, K // 32), 127, np.uint8)
                elif kind == "random":                           # any codes and any scale bytes, mixed inside a row
                    A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, .7, (M, 1))); X = rng.integers(0, 256, (N, K)).astype(np.uint8); SC = rng.integers(0, 128, (N, K // 32)).astype(np.uint8)
                else:                                            # the corners x = 0 / 15 with mu = 8 / 15
                    A = rng.laplace(size=(M, K)) * np.exp(rng.normal(0, .7, (M, 1))); X = rng.integers(0, 256, (N, K)).astype(np.uint8); SC = np.array([0, 7, 120, 127], np.uint8)[rng.integers(0, 4, (N, K // 32))]
                a = encode(A, b, w) if kind == "encoded" else with_q(encode(A, b, w), int(rng.integers(1, 33)))
                xb = act_bytes_a(X, SC, kx)
                Lw = decode_int(a)[0].astype(object); t = decode_int(a)[1]
                Kx = np.array([[int(K8[c & 127]) * (-1 if c & 128 else 1) * mm_of(SC[j, k // 32]) for k, c in enumerate(row)] for j, row in enumerate(X)], dtype=object)
                want = np.array([[int((Lw[i] * Kx[j]).sum()) for j in range(N)] for i in range(M)], dtype=object)
                tf = Fraction(float(np.float32(t)))
                for fn, name in ((lib.bsmf_gemm, "fast"), (lib.bsmf_gemm_ref, "reference")):
                    got, cd = run(fn, a, xb, ko)
                    check((got == want).all(), f"MF8-A {name} w={w} b={b} {M}x{N}x{K} {kind}: exact result differs")
                    ok = True
                    for i in range(M):
                        for j in range(N):
                            r = Fraction(int(want[i, j])) * tf / 256 * Fraction(2) ** (kx - 5 + 13 - ko); e_ = -(r.denominator.bit_length() - 1)
                            ok &= int(cd[i, j]) == ref_round(r.numerator, e_)
                    check(ok, f"MF8-A {name} w={w} b={b} {M}x{N}x{K} {kind}: MF16 codes differ")
                check_a(f"MF8-A w={w} b={b} {M}x{N}x{K} {kind}", a, xb, want, t, kx, ko)
                cases += 1
# static MF8 is the special case of equal scale bytes: scale byte 0 (mu 8, x 0) with kx - 3
for w, b in ((4, 16), (6, 32), (8, 8)):
    A = rng.laplace(size=(9, 128)); X = rng.integers(0, 256, (6, 128)).astype(np.uint8); kx = 2; a = encode(A, b, w)
    g1, c1 = run(lib.bsmf_gemm, a, act_bytes(X, kx), 1); g2, c2 = run(lib.bsmf_gemm, a, act_bytes_a(X, np.zeros((6, 4), np.uint8), kx - 3), 1)
    check((g1 * 8 == g2).all() and (c1 == c2).all(), f"static MF8 differs from MF8-A with equal scale bytes (w={w}, b={b})")
print(f"{cases} operand sets and {a_cases} MF16-A value sets, {'OK' if not fails else 'FAILED'} ({fails} failures)")
sys.exit(fails != 0)
