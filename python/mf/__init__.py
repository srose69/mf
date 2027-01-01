# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""MultiFloat (MF): number formats whose values are small integers, and exact
integer kernels for them (the Python interface of libmf).

    import mf
    # BSMF4 with blocks of 16, from a 2-D array (NumPy, PyTorch, ...)
    w = mf.Weights.encode(W, width=4, block=16)
    # MF8-A activations: a scale byte per block of 32 values
    x = mf.Acts.encode(X)
    # Y = X W^T, exact, rounded once to MF16-A; y.values: N x M float32
    y = mf.gemm(w, x)
    # the same bits on a CUDA device
    y = mf.gemm(w, x, device="cuda")

mf.torch.Linear and mf.torch.quantize put the kernels into PyTorch models."""

import ctypes
import operator

import numpy as np

from ._capi import (
    ACTS_MF8A,
    ACTS_MF16A,
    DEVICE_CPU,
    DEVICE_CUDA,
    DTYPE_F16,
    DTYPE_F32,
    KERNEL_AUTO,
    KERNEL_REFERENCE,
    LAYOUT_DWORD,
    LAYOUT_LANE,
    OUT_MF16,
    OUT_MF16A,
    TENSOR_AUTO_SCALE,
    TENSOR_FORMATS,
    ActsInfo,
    MFError,
    Options,
    Output,
    TensorInfo,
    WeightsInfo,
    check,
    lib,
)

__version__ = lib.mf_version().decode()
__all__ = [
    "Acts",
    "MFError",
    "Result",
    "Tensor",
    "Weights",
    "gemm",
    "has_cuda",
    "suggest_ko",
]
_OUTPUTS = {"mf16": OUT_MF16, "mf16a": OUT_MF16A}


def _integer(value, name, low=-(2**31), high=2**31 - 1):
    value = operator.index(value)
    if not low <= value <= high:
        raise ValueError(f"{name}: integer in [{low}, {high}] required")
    return value


def has_cuda():
    """True if libmf has the CUDA kernels and a device of compute capability
    6.1 or newer is present."""
    return bool(lib.mf_has_cuda())


def _array(a, name):
    """A C-contiguous 2-D float32 or float64 NumPy array of a (NumPy arrays,
    PyTorch tensors on any device, nested lists)."""
    if hasattr(a, "detach"):  # a PyTorch tensor
        a = a.detach().to("cpu")
        a = (
            a
            if str(a.dtype) in ("torch.float32", "torch.float64")
            else a.float()
        ).numpy()
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"{name}: a 2-D array is needed, got shape {a.shape}")
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float32)
    return np.ascontiguousarray(a)


class _Tensor:
    _free = None

    def __init__(self, handle):
        self._h = handle

    def __del__(self):
        if getattr(self, "_h", None):
            type(self)._free(self._h)
            self._h = None

    def to_bytes(self):
        """The bytes of the tensor (its layout is fixed down to the byte, see
        include/mf/formats/bsmf.hpp and mf8a.hpp)."""
        n = ctypes.c_size_t()
        p = self._bytes(self._h, ctypes.byref(n))
        return ctypes.string_at(p, n.value)

    def __reduce__(self):
        # copy, deepcopy and pickle go through the bytes: every Python object
        # owns its own tensor of the library
        return type(self).from_bytes, (self.to_bytes(),)


class Weights(_Tensor):
    """BSMF weights: rows x cols values of width 4, 6 or 8 with a 4-bit
    relative code per block and an 8-bit code per row."""

    _free = lib.mf_weights_free
    _bytes = lib.mf_weights_bytes

    @classmethod
    def encode(
        cls, w, width=4, block=16, device="cpu", profile="u", steps=None
    ):
        """Encodes rows x cols finite values (cols % block == 0, blocks of 8,
        16 or 32) for the kernels of `device` ("cpu" or "cuda": the layout of
        the elements that they read; a tensor of the other layout runs too,
        permuted on upload to a device or on the scalar CPU kernel). profile:
        "u" (the lattice of profile U) or "q" (the encoder fits the lattice to
        the weights). steps: the table of steps of profile Q, one byte per
        range, instead of the fitted one."""
        width = _integer(width, "width")
        block = _integer(block, "block")
        if steps is not None:
            steps = [_integer(s, "step", 0, 255) for s in steps]
        if device not in ("cpu", "cuda"):
            raise ValueError("Weights.encode: device is 'cpu' or 'cuda'")
        if profile not in ("u", "q"):
            raise ValueError("Weights.encode: profile is 'u' or 'q'")
        if steps is not None and profile != "q":
            raise ValueError(
                "Weights.encode: steps are the table of profile 'q'"
            )
        if steps is not None and len(steps) != {4: 4, 6: 8, 8: 16}.get(
            width, len(steps)
        ):
            raise ValueError(
                "Weights.encode: steps are 4, 8 or 16 bytes for the widths"
                " 4, 6 and 8"
            )
        a = _array(w, "Weights.encode")
        table = None if steps is None else (ctypes.c_uint8 * len(steps))(*steps)
        h = ctypes.c_void_p()
        f = (
            lib.mf_weights_encode_f64
            if a.dtype == np.float64
            else lib.mf_weights_encode_f32
        )
        layout = LAYOUT_DWORD if device == "cpu" else LAYOUT_LANE
        check(
            f(
                a.ctypes.data,
                a.shape[0],
                a.shape[1],
                int(width),
                int(block),
                layout,
                int(profile == "q"),
                table,
                ctypes.byref(h),
            )
        )
        return cls(h.value)

    @classmethod
    def from_bytes(cls, data):
        b = bytes(data)
        h = ctypes.c_void_p()
        check(lib.mf_weights_load(b, len(b), ctypes.byref(h)))
        return cls(h.value)

    @property
    def info(self):
        i = WeightsInfo()
        check(lib.mf_weights_get_info(self._h, ctypes.byref(i)))
        return i

    width = property(lambda self: self.info.width)
    block = property(lambda self: self.info.block)
    q = property(
        lambda self: self.info.q
    )  # the range of the relative code, q / 4 octaves
    rows = property(lambda self: self.info.rows)
    cols = property(lambda self: self.info.cols)
    scale = property(lambda self: self.info.scale)  # the float32 tensor scale t
    layout = property(
        lambda self: self.info.layout
    )  # LAYOUT_LANE (CUDA kernels) or LAYOUT_DWORD (CPU kernels)
    profile = property(
        lambda self: self.info.profile
    )  # 0: profile U, 1: profile Q
    shape = property(lambda self: (self.rows, self.cols))

    def decode(self):
        """The values, rows x cols float32."""
        out = np.empty(self.shape, np.float32)
        check(lib.mf_weights_decode(self._h, out.ctypes.data))
        return out

    def __repr__(self):
        i = self.info
        return (
            f"mf.Weights(BSMF{i.width}, blocks of {i.block}, "
            f"{i.rows} x {i.cols}, q = {i.q})"
        )


class Acts(_Tensor):
    """Activations: rows x cols codes of 8 bits (MF8-A) or 16 bits (MF16-A)
    with a scale byte per block of 32 values; there are no static
    activations."""

    _free = lib.mf_acts_free
    _bytes = lib.mf_acts_bytes

    @classmethod
    def encode(cls, x, width=8, kx=None):
        """MF8-A (width 8) or MF16-A (width 16), cols % 32 == 0. kx None: the
        exponent that puts the smallest nonzero block at the scale byte 0. A
        given kx encodes every row the same in every batch."""
        width = _integer(width, "width")
        if kx is not None:
            kx = _integer(kx, "kx", -32768, 32767)
        if width not in (8, 16):
            raise ValueError("Acts.encode: width is 8 (MF8-A) or 16 (MF16-A)")
        a = _array(x, "Acts.encode")
        h = ctypes.c_void_p()
        if kx is not None:
            a = np.ascontiguousarray(a, np.float32)
            f = (
                lib.mf_acts_encode_mf8a_f32
                if width == 8
                else lib.mf_acts_encode_mf16a_f32
            )
            check(
                f(
                    a.ctypes.data,
                    a.shape[0],
                    a.shape[1],
                    int(kx),
                    ctypes.byref(h),
                )
            )
        else:
            f = (
                lib.mf_acts_encode_f64
                if a.dtype == np.float64
                else lib.mf_acts_encode_f32
            )
            check(
                f(
                    a.ctypes.data,
                    a.shape[0],
                    a.shape[1],
                    ACTS_MF8A if width == 8 else ACTS_MF16A,
                    ctypes.byref(h),
                )
            )
        return cls(h.value)

    @classmethod
    def from_bytes(cls, data):
        b = bytes(data)
        h = ctypes.c_void_p()
        check(lib.mf_acts_load(b, len(b), ctypes.byref(h)))
        return cls(h.value)

    @property
    def info(self):
        i = ActsInfo()
        check(lib.mf_acts_get_info(self._h, ctypes.byref(i)))
        return i

    rows = property(lambda self: self.info.rows)
    cols = property(lambda self: self.info.cols)
    kx = property(lambda self: self.info.kx)
    width = property(lambda self: self.info.width)
    shape = property(lambda self: (self.rows, self.cols))

    def decode(self):
        """The values, rows x cols float32."""
        out = np.empty(self.shape, np.float32)
        check(lib.mf_acts_decode(self._h, out.ctypes.data))
        return out

    def __repr__(self):
        i = self.info
        return (
            f"mf.Acts({'MF16-A' if i.width == 16 else 'MF8-A'}, "
            f"{i.rows} x {i.cols}, kx = {i.kx})"
        )


class Tensor:
    """A general MF tensor: rows x cols elements of one of the formats MF4, MF6,
    MF8 or MF16 in profile Q or U, a tensor exponent, and optionally a 16-bit
    multiplier for every block of values of a row. It is a weight or an
    activation: `mf.torch` takes it as the weight of `F.linear` against MF-A
    activations. The tensor is in memory of the library (a copy of the values);
    it runs on a CUDA device without blocks, and with blocks on the CPU."""

    _FORMATS = TENSOR_FORMATS
    _free = lib.mf_tensor_free

    def __init__(self, handle):
        self._h = handle

    def __del__(self):
        if getattr(self, "_h", None):
            type(self)._free(self._h)
            self._h = None

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # a tensor-like object for PyTorch, so that mf.torch can take it as the
        # weight of F.linear against Acts; nothing else is defined on it
        import torch

        if func is not torch.nn.functional.linear:
            return NotImplemented
        from . import torch as mft

        return mft.Acts.__torch_function__(func, types, args, kwargs or {})

    def __reduce__(self):
        raise TypeError("an MF tensor has no serialized bytes yet")

    @classmethod
    def from_values(cls, x, format="mf8u", scale=None, block=0):
        """Quantizes rows x cols values (a 2-D array as for `Weights.encode`;
        float64 is rounded to float32) to the nearest nodes of `format`
        ("mf4q", "mf4u", "mf6q", "mf6u", "mf8q", "mf8u", "mf16q" or "mf16u"),
        ties toward the smaller magnitude. scale: the tensor exponent, -160 to
        160 (None: the smallest at which the largest value, or with blocks the
        largest block, does not saturate). block: 0 for one exponent for the
        tensor, or a multiple of 8 (the values of a block of a row then have a
        multiplier of their own). A NaN becomes the code 0 and an infinity
        saturates; `flags` says so."""
        if format not in cls._FORMATS:
            raise ValueError(f"Tensor: format is one of {cls._FORMATS}")
        scale = (
            TENSOR_AUTO_SCALE
            if scale is None
            else _integer(scale, "scale", -160, 160)
        )
        block = _integer(block, "block", 0, 2**31 - 1)
        a = np.ascontiguousarray(_array(x, "x"), dtype=np.float32)
        h = ctypes.c_void_p()
        check(
            lib.mf_tensor_from_values(
                a.ctypes.data,
                DTYPE_F32,
                a.shape[0],
                a.shape[1],
                cls._FORMATS.index(format),
                scale,
                block,
                ctypes.byref(h),
            )
        )
        return cls(h)

    @property
    def info(self):
        i = TensorInfo()
        check(lib.mf_tensor_get_info(self._h, ctypes.byref(i)))
        return i

    shape = property(lambda self: (self.info.rows, self.info.cols))
    format = property(lambda self: self._FORMATS[self.info.format])
    scale = property(lambda self: self.info.scale)
    block = property(lambda self: self.info.block)
    flags = property(lambda self: self.info.flags)

    def values(self, dtype=np.float32):
        """The values, rows x cols float32 or float16: each is computed
        exactly and rounded to nearest even."""
        kind = {np.float32: DTYPE_F32, np.float16: DTYPE_F16}.get(
            np.dtype(dtype).type
        )
        if kind is None:
            raise ValueError("Tensor.values: dtype is float32 or float16")
        out = np.empty(self.shape, dtype)
        check(lib.mf_tensor_to_values(self._h, kind, out.ctypes.data))
        return out

    def requantize(self, format, scale):
        """The tensor in another format and exponent (-160 to 160): the exact
        values, rounded once. The result has no blocks."""
        if format not in self._FORMATS:
            raise ValueError(f"Tensor: format is one of {self._FORMATS}")
        h = ctypes.c_void_p()
        check(
            lib.mf_tensor_requantize(
                self._h,
                self._FORMATS.index(format),
                _integer(scale, "scale", -160, 160),
                ctypes.byref(h),
            )
        )
        return Tensor(h)

    def __repr__(self):
        i = self.info
        return (
            f"mf.Tensor({self._FORMATS[i.format]}, {i.rows} x {i.cols}, "
            f"scale {i.scale}, blocks of {i.block})"
        )


class Result:
    """The output of a product of M weight rows and N activation rows.
    values  N x M float32 (token-major, as torch.nn.Linear); exact: every MF16
            and MF16-A value is a float
    codes   MF16: M x N uint16; MF16-A: N x ystride uint16 (the padding after
            M is zero)
    scales  MF16-A: N x sstride scale bytes (one per block of 32 outputs),
            None for MF16
    exact   with gemm(..., exact=True): the exact results acc Q, an M x N
            array of Python integers
    """

    def __init__(self, output, ko, values, codes, scales, exact):
        (
            self.output,
            self.ko,
            self.values,
            self.codes,
            self.scales,
            self.exact,
        ) = (output, ko, values, codes, scales, exact)

    def __repr__(self):
        return (
            f"mf.Result({self.output}, "
            f"{self.values.shape[0]} x {self.values.shape[1]}, ko = {self.ko})"
        )


def suggest_ko(w, x, output="mf16a"):
    """An output scale 2^ko under which no output of w x^T saturates."""
    return lib.mf_suggest_ko(w._h, x._h, _OUTPUTS[output])


def gemm(
    w, x, output="mf16a", ko=None, device="cpu", exact=False, reference=False
):
    """Y = X W^T: exact integer accumulation, one rounding to MF16-A ("mf16a",
    a scale byte per block of 32 outputs) or MF16 ("mf16"), output scale 2^ko
    (None: suggest_ko). device: "cpu", "cuda" or "cuda:<index>"; reference:
    the scalar CPU kernel. The results are the same bits on every device and
    kernel.
    """
    if output not in _OUTPUTS:
        raise ValueError(f"output: 'mf16a' or 'mf16', got {output!r}")
    M, N = w.rows, x.rows
    if ko is None:
        ko = suggest_ko(w, x, output)
    ko = _integer(ko, "ko", -32768, 32767)
    a = output == "mf16a"
    codes = np.zeros((N, lib.mf_mf16a_ystride(M)) if a else (M, N), np.uint16)
    scales = np.zeros((N, lib.mf_mf16a_sstride(M)), np.uint8) if a else None
    values = np.empty((N, M), np.float32)
    hi = np.empty((M, N), np.int64) if exact else None
    lo = np.empty((M, N), np.uint64) if exact else None
    y = Output(
        _OUTPUTS[output],
        int(ko),
        codes.ctypes.data,
        scales.ctypes.data if a else None,
        values.ctypes.data,
        hi.ctypes.data if exact else None,
        lo.ctypes.data if exact else None,
    )
    dev, _, index = str(device).partition(":")
    if dev not in ("cpu", "cuda"):
        raise ValueError(
            f"device: 'cpu', 'cuda' or 'cuda:<index>', got {device!r}"
        )
    opt = Options(
        DEVICE_CUDA if dev == "cuda" else DEVICE_CPU,
        KERNEL_REFERENCE if reference else KERNEL_AUTO,
        int(index or 0),
    )
    check(lib.mf_gemm(w._h, x._h, ctypes.byref(y), ctypes.byref(opt)))
    ex = None
    if exact:
        ex = np.empty((M, N), dtype=object)
        for i in range(M):
            for j in range(N):
                ex[i, j] = (int(hi[i, j]) << 64) | int(lo[i, j])
    return Result(output, int(ko), values, codes, scales, ex)
