# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""ctypes bindings of libmf (include/mf/mf.h).

The library is looked up in this order: the path in the environment variable
MF_LIBRARY, the package directory (an installed wheel), the build trees of the
repository (build/*/libmf.so)."""

import ctypes
import glob
import os

_NAMES = ("libmf.so", "libmf.dylib", "mf.dll")


def _find():
    path = os.environ.get("MF_LIBRARY")
    if path:
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    for name in _NAMES:
        if os.path.exists(os.path.join(here, name)):
            return os.path.join(here, name)
    root = os.path.dirname(os.path.dirname(here))
    found = sorted(
        glob.glob(os.path.join(root, "build", "*", "libmf.so")),
        key=os.path.getmtime,
        reverse=True,
    )
    if found:
        return found[0]
    raise OSError(
        "libmf not found: install the package (pip install .), or build the "
        "repository (cmake --preset release) or set MF_LIBRARY"
    )


lib = ctypes.CDLL(_find())
P, SZ, I, F = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float
I64, U64, U32, U16 = (
    ctypes.c_int64,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint16,
)

# the status codes of mf_status
(
    OK,
    ERROR_ARGUMENT,
    ERROR_FORMAT,
    ERROR_NOT_BUILT,
    ERROR_CUDA,
    ERROR_MEMORY,
    ERROR_INTERNAL,
) = range(7)
OUT_MF16, OUT_MF16A = 0, 1
DEVICE_CPU, DEVICE_CUDA = 0, 1
KERNEL_AUTO, KERNEL_REFERENCE = 0, 1
ACTS_MF8A, ACTS_MF16A = 0, 1


class WeightsInfo(ctypes.Structure):
    _fields_ = [
        ("width", I),
        ("block", I),
        ("q", I),
        ("rows", SZ),
        ("cols", SZ),
        ("scale", F),
        ("layout", I),
        ("profile", I),
    ]


LAYOUT_LANE, LAYOUT_DWORD = (
    0,
    1,
)  # mf_layout: the CUDA kernels read lane, the CPU kernels dword


class ActsInfo(ctypes.Structure):
    _fields_ = [("rows", SZ), ("cols", SZ), ("kx", I), ("width", I)]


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
    _fields_ = [("device", I), ("kernel", I), ("cuda_device", I), ("stream", P)]


class TensorInfo(ctypes.Structure):
    """mf_tensor_info: the header of an MF tensor."""

    _fields_ = [
        ("rows", SZ),
        ("cols", SZ),
        ("format", I),
        ("scale", I),
        ("block", I),
        ("flags", ctypes.c_uint),
    ]


class ActsRef(ctypes.Structure):
    """An MF-A tensor in memory of the caller: its codes and scale bytes
    (mf_acts_ref)."""

    _fields_ = [
        ("codes", P),
        ("scales", P),
        ("rows", SZ),
        ("cols", SZ),
        ("width", I),
        ("kx", I),
    ]


DTYPE_F32, DTYPE_F16, DTYPE_BF16 = 0, 1, 2  # mf_dtype
# mf_format: the element formats of the MF tensors, in the order of the enum
TENSOR_FORMATS = (
    "mf4q",
    "mf4u",
    "mf6q",
    "mf6u",
    "mf8q",
    "mf8u",
    "mf16q",
    "mf16u",
)
TENSOR_AUTO_SCALE = 1000  # MF_TENSOR_AUTO_SCALE: the exponent of the data
AUTO = -(2**31)  # MF_AUTO: an exponent that the call chooses from the data


class MFError(RuntimeError):
    """A failed call of libmf; `status` is its mf_status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _sig(name, res, *args):
    f = getattr(lib, name)
    f.restype = res
    f.argtypes = list(args)


for _name, _res, _args in (
    ("mf_version", ctypes.c_char_p, ()),
    ("mf_last_error", ctypes.c_char_p, ()),
    ("mf_has_cuda", I, ()),
    ("mf_weights_encode_f32", I, (P, SZ, SZ, I, I, I, I, P, P)),
    ("mf_weights_encode_f64", I, (P, SZ, SZ, I, I, I, I, P, P)),
    ("mf_weights_load", I, (P, SZ, P)),
    ("mf_weights_bytes", P, (P, P)),
    ("mf_weights_get_info", I, (P, P)),
    ("mf_weights_decode", I, (P, P)),
    ("mf_weights_free", None, (P,)),
    ("mf_acts_encode_f32", I, (P, SZ, SZ, I, P)),
    ("mf_acts_encode_f64", I, (P, SZ, SZ, I, P)),
    ("mf_acts_encode_mf8a_f32", I, (P, SZ, SZ, I, P)),
    ("mf_acts_encode_mf16a_f32", I, (P, SZ, SZ, I, P)),
    ("mf_acts_load", I, (P, SZ, P)),
    ("mf_acts_bytes", P, (P, P)),
    ("mf_acts_get_info", I, (P, P)),
    ("mf_acts_decode", I, (P, P)),
    ("mf_acts_free", None, (P,)),
    ("mf_gemm", I, (P, P, P, P)),
    ("mf_suggest_ko", I, (P, P, I)),
    ("mf_acts_code_stride", SZ, (SZ, I)),
    ("mf_acts_scale_stride", SZ, (SZ,)),
    ("mf_acts_find_exponent", I, (P, I, SZ, SZ, I, P, P)),
    ("mf_acts_from_values", I, (P, I, P, P)),
    ("mf_acts_to_values", I, (P, I, P, P)),
    ("mf_weights_to_values", I, (P, I, P, P)),
    ("mf_linear", I, (P, P, P, I, P)),
    ("mf_add", I, (P, P, P, I, P)),
    ("mf_mul", I, (P, P, P, I, P)),
    ("mf_sigmoid", I, (P, P, I, P, P)),
    ("mf_tanh", I, (P, P, I, P, P)),
    ("mf_gelu", I, (P, P, I, P, P)),
    ("mf_exp2", I, (P, P, I, P, P)),
    ("mf_exp", I, (P, P, I, P, P)),
    ("mf_log2", I, (P, P, I, P, P)),
    ("mf_sqrt", I, (P, P, I, P, P)),
    ("mf_rsqrt", I, (P, P, I, P, P)),
    ("mf_silu", I, (P, P, I, P, P)),
    ("mf_softmax", I, (P, P, I, P, P)),
    ("mf_pow", I, (P, P, P, I, P, P)),
    ("mf_div", I, (P, P, P, I, P, P)),
    ("mf_swiglu", I, (P, P, P, I, P, P)),
    ("mf_rmsnorm", I, (P, P, U32, I, P, I, P, P)),
    ("mf_mf16a_ystride", SZ, (SZ,)),
    ("mf_mf16a_sstride", SZ, (SZ,)),
    ("mf_decode_mf16", I, (P, SZ, SZ, I, P)),
    ("mf_decode_mf16a", I, (P, P, SZ, SZ, I, P)),
    ("mf_round_mf16", U16, (I64, U64, I)),
    ("mf_round_mf16_div", U16, (I64, U64, I, U32)),
    ("mf_mf16a_scale_byte", U32, (U64, U64, I)),
    ("mf_mf16a_encode", I, (P, P, SZ, SZ, I, P, P)),
    ("mf_output_scaling", None, (F, I, I, P, P)),
    ("mf_rel_table", I, (I, P)),
    ("mf_tensor_from_values", I, (P, I, SZ, SZ, I, I, I, P)),
    ("mf_tensor_get_info", I, (P, P)),
    ("mf_tensor_to_values", I, (P, I, P)),
    ("mf_tensor_requantize", I, (P, I, I, P)),
    ("mf_tensor_linear", I, (P, P, P, I, P)),
    ("mf_tensor_free", None, (P,)),
):
    _sig(_name, _res, *_args)


def check(status):
    """Raises MFError for a status other than MF_OK."""
    if status != OK:
        raise MFError(status, lib.mf_last_error().decode())
