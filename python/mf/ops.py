# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Native operations on mf.Acts and mf.torch.Acts.

Operations round once into MF16-A and return the input's activation type.
An mf.Acts runs on the CPU. An mf.torch.Acts runs on its current device.
ko selects the output scale 2**ko. With ko=None the operation chooses it.
"""
import math
import struct

import mf
from . import _capi as _c

__all__ = [
    "add",
    "mul",
    "div",
    "pow",
    "sigmoid",
    "tanh",
    "gelu",
    "silu",
    "swiglu",
    "exp2",
    "exp",
    "log2",
    "sqrt",
    "rsqrt",
    "softmax",
    "rms_norm",
]

# The MF-A header in include/mf/formats/mf8a.hpp. The C stride functions
# describe the two regions that follow it.
_HEADER = struct.Struct("<4sBBhII")


def _host_ref(x):
    info = x.info
    codes = _c.lib.mf_acts_bytes(x._h, None) + _HEADER.size
    scales = codes + info.rows * _c.lib.mf_acts_code_stride(info.cols, info.width)
    return _c.ActsRef(codes, scales, info.rows, info.cols, info.width, info.kx)


def _epsilon(eps):
    if not 0 < eps < math.inf:
        raise ValueError("rms_norm: eps is positive and finite")
    mantissa, exponent = math.frexp(eps)
    return int(mantissa * 2**32), exponent - 32


def _host_operation(name, operands, ko, eps):
    refs = [_host_ref(x) for x in operands]
    rows, cols = refs[0].rows, refs[0].cols
    args = [_c.ctypes.byref(ref) for ref in refs]
    if name == "rms_norm":
        if refs[1].rows != 1 or refs[1].cols != cols:
            raise ValueError(f"rms_norm: gain must have one row of {cols} features")
        args.extend(_epsilon(eps))
        name = "rmsnorm"
    elif any((ref.rows, ref.cols) != (rows, cols) for ref in refs[1:]):
        raise ValueError("operands must have the same shape")

    scale = _c.AUTO if ko is None else mf._integer(ko, "ko", -32768, 32767)
    code_bytes = rows * _c.lib.mf_acts_code_stride(cols, 16)
    scale_bytes = rows * _c.lib.mf_acts_scale_stride(cols)
    data = _c.ctypes.create_string_buffer(_HEADER.size + code_bytes + scale_bytes)
    codes = _c.ctypes.addressof(data) + _HEADER.size
    result = _c.ActsRef(codes, codes + code_bytes, rows, cols, 16, 0)
    args.extend((_c.ctypes.byref(result), scale))
    if name not in ("add", "mul"):
        args.append(None)  # optional flags
    _c.check(getattr(_c.lib, f"mf_{name}")(*args, None))

    kx = mf._integer(result.kx, "result exponent", -32768, 32767)
    _HEADER.pack_into(data, 0, b"MFAC", 16, 1, kx, rows, cols)
    handle = _c.ctypes.c_void_p()
    _c.check(_c.lib.mf_acts_load(data, len(data), _c.ctypes.byref(handle)))
    return mf.Acts(handle.value)


def _apply(name, operands, ko, *, eps=None):
    if all(isinstance(x, mf.Acts) for x in operands):
        return _host_operation(name, operands, ko, eps)
    torch_api = getattr(mf, "torch", None)
    if torch_api is not None and all(
        isinstance(x, torch_api.Acts) for x in operands
    ):
        kwargs = {"eps": eps} if name == "rms_norm" else {}
        return getattr(torch_api, name)(*operands, ko=ko, **kwargs)
    raise TypeError("operands must all be mf.Acts or all be mf.torch.Acts")


def add(a, b, ko=None):
    """Add two activations of the same shape."""
    return _apply("add", (a, b), ko)


def mul(a, b, ko=None):
    """Multiply two activations elementwise."""
    return _apply("mul", (a, b), ko)


def div(x, y, ko=None):
    """Divide two activations elementwise."""
    return _apply("div", (x, y), ko)


def pow(x, y, ko=None):
    """Raise each element of x to its corresponding exponent in y."""
    return _apply("pow", (x, y), ko)


def sigmoid(x, ko=None):
    return _apply("sigmoid", (x,), ko)


def tanh(x, ko=None):
    return _apply("tanh", (x,), ko)


def gelu(x, ko=None):
    """Compute GELU in its tanh form."""
    return _apply("gelu", (x,), ko)


def silu(x, ko=None):
    return _apply("silu", (x,), ko)


def swiglu(gate, up, ko=None):
    """Compute silu(gate) * up with one rounding."""
    return _apply("swiglu", (gate, up), ko)


def exp2(x, ko=None):
    return _apply("exp2", (x,), ko)


def exp(x, ko=None):
    return _apply("exp", (x,), ko)


def log2(x, ko=None):
    return _apply("log2", (x,), ko)


def sqrt(x, ko=None):
    return _apply("sqrt", (x,), ko)


def rsqrt(x, ko=None):
    return _apply("rsqrt", (x,), ko)


def softmax(x, ko=None):
    """Compute softmax along the last dimension."""
    return _apply("softmax", (x,), ko)


def rms_norm(x, gain, eps=1e-6, ko=None):
    """Normalize each row of x and multiply by one row of gains."""
    return _apply("rms_norm", (x, gain), ko, eps=eps)
