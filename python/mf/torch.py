# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""MF in PyTorch: the formats as tensor types, not as a quantization of floats.

    import torch, mf.torch as mft

    # BSMF4 weights
    w = mft.Weights.from_float(linear.weight, width=4, block=16)
    # MF16-A activations
    x = mft.Acts.from_float(h)
    # MF16-A, exact
    y = torch.nn.functional.linear(x, w)
    # y as it is
    z = torch.nn.functional.linear(y, w2)
    # a cast, as any other
    out = z.to(torch.bfloat16)

`Acts` (MF8-A, MF16-A) and `Weights` (BSMF) are torch.Tensor subclasses that
hold the data of the format: the codes and the scale bytes, the bytes of the
weights. They live on a CPU or a CUDA device and the product runs there, on the
current stream, with no trip through the host and no float between the layers.
A tensor reports a 8-bit or 16-bit integer dtype (it holds the codes of the
format; torch has no dtype for a new number format), and `.to(dtype)` with a
floating-point dtype casts its values.

What a tensor of the format supports: F.linear(Acts, Weights), `.to(dtype)` and
`.to(device)`, detach, clone, views of the leading dimensions, select, slice and
cat along dim 0, and the native sum and product of two Acts (`x + y`, `x * y`,
mf.ops). Every other operation raises NotImplementedError: there is no silent
trip through float (the norm, the activation functions and the softmax are the
next native operations of mf.ops).

`Linear` is the layer for models: it takes an Acts and returns an Acts, or
takes a float tensor (a cast in, a cast out, with gradients for the input: the
weights are fixed, `dX = dY W`).

The exponent kx of an Acts is that of the tensor (the encoders choose it from
the data, or take it); the output scale ko of a product is chosen from the
operands, or given (`Weights.ko`, `Linear.calibrate`). A given ko and kx make
a layer independent of its batch and of the device, and make the calls
asynchronous; chosen ones read a result back."""
import math

import torch

import mf
from mf import _capi as _c

__all__ = ["Acts", "Weights", "Linear", "convert", "add", "mul"]

_DTYPE_CODES = {
    torch.float32: _c.DTYPE_F32,
    torch.float16: _c.DTYPE_F16,
    torch.bfloat16: _c.DTYPE_BF16,
}
_CODE_DTYPES = {8: torch.uint8, 16: torch.int16}
aten = torch.ops.aten


def _options(device):
    """The options of a call of libmf on the device of a tensor."""
    if device.type == "cuda":
        index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        stream = torch.cuda.current_stream(index).cuda_stream
        return _c.Options(_c.DEVICE_CUDA, _c.KERNEL_AUTO, index, stream)
    if device.type == "cpu":
        return _c.Options(_c.DEVICE_CPU, _c.KERNEL_AUTO, 0, None)
    raise ValueError(f"MF runs on a CPU or a CUDA device, not on {device}")


def _rows(shape):
    return math.prod(shape[:-1])


def _ref(codes, scales, rows, cols, width, kx):
    return _c.ActsRef(
        codes.data_ptr(), scales.data_ptr(), rows, cols, width, kx
    )


def _float_dtype(dtype):
    if dtype not in _DTYPE_CODES:
        raise TypeError(
            f"a cast to {dtype}: MF casts to float32, float16, " "bfloat16"
        )
    return _DTYPE_CODES[dtype]


class Acts(torch.Tensor):
    """Activations in MF8-A or MF16-A: rows x cols values with a scale byte
    per block of 32 and the exponent kx of the tensor. The leading dimensions
    of the shape are rows; the last one is the features (a multiple of 32 for
    an operand of a product)."""

    @staticmethod
    def __new__(cls, codes, scales, width, kx, shape):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tuple(shape),
            dtype=_CODE_DTYPES[width],
            device=codes.device,
            requires_grad=False,
        )

    def __init__(self, codes, scales, width, kx, shape):
        super().__init__()
        self.codes, self.scales, self.width, self.kx = codes, scales, width, kx

    def __tensor_flatten__(self):
        return ["codes", "scales"], {
            "width": self.width,
            "kx": self.kx,
            "shape": tuple(self.shape),
        }

    @staticmethod
    def __tensor_unflatten__(inner, meta, outer_size, outer_stride):
        return Acts(
            inner["codes"],
            inner["scales"],
            meta["width"],
            meta["kx"],
            meta["shape"],
        )

    @classmethod
    def from_float(cls, x, width=16, kx=None):
        """Encodes the values of a float32, float16 or bfloat16 tensor (finite,
        the last dimension a multiple of 32) as MF8-A (width 8) or MF16-A
        (16). kx None: the exponent that puts the smallest nonzero block at
        the scale byte 0 (reads the tensor back); a given kx encodes a row the
        same in every batch."""
        width = mf._integer(width, "width")
        if kx is not None:
            kx = mf._integer(kx, "kx", -32768, 32767)
        if x.dtype not in _DTYPE_CODES:
            x = x.float()
        x = x.contiguous()
        cols = x.shape[-1]
        rows = _rows(x.shape)
        if cols % 32 or width not in (8, 16):
            raise ValueError(
                "Acts: MF8-A or MF16-A of rows whose length is a "
                f"multiple of 32, got width {width}, {cols}"
            )
        codes = torch.empty(
            (rows, mf._capi.lib.mf_acts_code_stride(cols, width)),
            dtype=torch.uint8,
            device=x.device,
        )
        scales = torch.empty(
            (rows, mf._capi.lib.mf_acts_scale_stride(cols)),
            dtype=torch.uint8,
            device=x.device,
        )
        ref = _ref(
            codes, scales, rows, cols, width, _c.AUTO if kx is None else int(kx)
        )
        _c.check(
            _c.lib.mf_acts_from_values(
                x.data_ptr(),
                _DTYPE_CODES[x.dtype],
                _c.ctypes.byref(ref),
                _c.ctypes.byref(_options(x.device)),
            )
        )
        return cls(codes, scales, width, ref.kx, x.shape)

    def _as_ref(self):
        return _ref(
            self.codes,
            self.scales,
            _rows(self.shape),
            self.shape[-1],
            self.width,
            self.kx,
        )

    def _values(self, dtype):
        """The values as a tensor of a floating-point dtype (a cast)."""
        type_code = _float_dtype(dtype)
        out = torch.empty(self.shape, dtype=dtype, device=self.codes.device)
        if math.prod(self.shape) == 0:
            return out
        ref = self._as_ref()
        _c.check(
            _c.lib.mf_acts_to_values(
                _c.ctypes.byref(ref),
                type_code,
                out.data_ptr(),
                _c.ctypes.byref(_options(out.device)),
            )
        )
        return out

    def _replace(self, codes=None, scales=None, shape=None):
        return Acts(
            self.codes if codes is None else codes,
            self.scales if scales is None else scales,
            self.width,
            self.kx,
            self.shape if shape is None else shape,
        )

    def __repr__(self, *, tensor_contents=None):
        return (
            f"mf.torch.Acts(MF{self.width}-A, shape={tuple(self.shape)}, "
            f"kx={self.kx}, device='{self.device}')"
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            return _functional_linear(*args, **kwargs)
        return _plain_function(func, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        x = args[0]
        if func in (aten.detach.default, aten.alias.default):
            return x._replace()
        if func is aten.clone.default:
            return x._replace(x.codes.clone(), x.scales.clone())
        if func is aten._to_copy.default:
            return _to_copy(x, **kwargs)
        if func in (
            aten.view.default,
            aten._unsafe_view.default,
            aten.reshape.default,
        ):
            return _reshape(x, args[1])
        if (
            func is aten.select.int
            and args[1] in (0, -len(x.shape))
            and len(x.shape) == 2
        ):
            i = args[2]
            if not -x.shape[0] <= i < x.shape[0]:
                raise IndexError("MF-A row index out of range")
            i %= x.shape[0]
            return x._replace(
                x.codes[i : i + 1], x.scales[i : i + 1], (x.shape[1],)
            )
        if func is aten.slice.Tensor and args[1] == 0 and len(x.shape) == 2:
            start, stop, step = _slice(x.shape[0], *args[2:])
            if step == 1:
                return x._replace(
                    x.codes[start:stop],
                    x.scales[start:stop],
                    (max(0, stop - start), x.shape[1]),
                )
        if func is aten.cat.default and (len(args) < 2 or args[1] == 0):
            return _cat(args[0])
        if (
            func in (aten.add.Tensor, aten.mul.Tensor)
            and isinstance(args[1], Acts)
            and kwargs.get("alpha", 1) == 1
        ):
            return (add if func is aten.add.Tensor else mul)(x, args[1])
        raise NotImplementedError(
            f"{func} on MF-A activations: there is no native operation yet "
            "(use mf.ops, or cast with .to(dtype) explicitly)"
        )


def _plain_function(func, args, kwargs):
    """Calls a torch function on the arguments through the dispatcher without
    the conversion of its result to the subclass: a cast gives a plain tensor.
    """
    with torch._C.DisableTorchFunctionSubclass():
        return func(*args, **kwargs)


def _slice(size, start=None, stop=None, step=1):
    return slice(start, stop, step).indices(size)


def _to_copy(x, dtype=None, device=None, **_):
    if dtype is not None and dtype.is_floating_point:
        values = x._values(dtype)
        return values if device is None else values.to(device)
    if dtype is not None and dtype != x.dtype:
        raise TypeError(
            f"a cast of MF-A activations to {dtype}: use a "
            "floating-point dtype"
        )
    if device is None:
        return x._replace(x.codes.clone(), x.scales.clone())
    return x._replace(x.codes.to(device), x.scales.to(device))


def _reshape(x, size):
    size = list(size)
    total = math.prod(x.shape)
    if -1 in size:
        size[size.index(-1)] = total // -math.prod(size)
    if not size or size[-1] != x.shape[-1] or math.prod(size) != total:
        raise NotImplementedError(
            "MF-A activations reshape in the leading dimensions only"
        )
    return x._replace(shape=tuple(size))


def _cat(tensors):
    first = tensors[0]
    if any(
        not isinstance(t, Acts)
        or t.width != first.width
        or t.kx != first.kx
        or t.shape[1:] != first.shape[1:]
        for t in tensors
    ):
        raise ValueError(
            "cat of MF-A activations of the same format, "
            "exponent and features"
        )
    codes = torch.cat([t.codes for t in tensors])
    scales = torch.cat([t.scales for t in tensors])
    return Acts(
        codes,
        scales,
        first.width,
        first.kx,
        (sum(t.shape[0] for t in tensors),) + tuple(first.shape[1:]),
    )


class Weights(torch.Tensor):
    """BSMF weights, rows x cols values of width 4, 6 or 8: the bytes of the
    tensor (formats/bsmf.hpp). `ko`: the output scale of the products with
    these weights (None: chosen from the operands of every product)."""

    @staticmethod
    def __new__(cls, data, shape, ko=None):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tuple(shape),
            dtype=torch.uint8,
            device=data.device,
            requires_grad=False,
        )

    def __init__(self, data, shape, ko=None):
        super().__init__()
        self.data_bytes, self.ko, self._tensor = data, ko, None

    def __tensor_flatten__(self):
        return ["data_bytes"], {"shape": tuple(self.shape), "ko": self.ko}

    @staticmethod
    def __tensor_unflatten__(inner, meta, outer_size, outer_stride):
        return Weights(inner["data_bytes"], meta["shape"], meta["ko"])

    @classmethod
    def from_float(
        cls, w, width=4, block=16, device=None, profile="u", steps=None, ko=None
    ):
        """Encodes a 2-D float tensor (finite, cols % block == 0) as BSMF
        weights of the width and block size, for the device (None: that of w).
        profile: "u", or "q" (the encoder fits the lattice to the weights;
        steps: the table of profile Q instead of the fitted one)."""
        device = torch.device(device) if device is not None else w.device
        kind = "cuda" if device.type == "cuda" else "cpu"
        packed = mf.Weights.encode(w, width, block, kind, profile, steps)
        data = torch.frombuffer(
            bytearray(packed.to_bytes()), dtype=torch.uint8
        ).to(device)
        out = cls(data, packed.shape, ko)
        out._tensor = packed
        return out

    @property
    def tensor(self):
        """The tensor of the library (mf.Weights) of these bytes."""
        if self._tensor is None:
            host = self.data_bytes.detach().cpu().numpy().tobytes()
            self._tensor = mf.Weights.from_bytes(host)
        return self._tensor

    def _values(self, dtype):
        out = torch.empty(self.shape, dtype=dtype, device=self.device)
        _c.check(
            _c.lib.mf_weights_to_values(
                self.tensor._h,
                _float_dtype(dtype),
                out.data_ptr(),
                _c.ctypes.byref(_options(out.device)),
            )
        )
        return out

    def __repr__(self, *, tensor_contents=None):
        return (
            f"mf.torch.Weights({self.tensor!r}, ko={self.ko}, "
            f"device='{self.device}')"
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return _plain_function(func, args, kwargs or {})

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        w = args[0]
        if func in (aten.detach.default, aten.alias.default):
            out = Weights(w.data_bytes, w.shape, w.ko)
            out._tensor = w._tensor
            return out
        if func is aten.clone.default:
            return Weights(w.data_bytes.clone(), w.shape, w.ko)
        if func is aten._to_copy.default:
            dtype, device = kwargs.get("dtype"), kwargs.get("device")
            if dtype is not None and dtype.is_floating_point:
                values = w._values(dtype)
                return values if device is None else values.to(device)
            if dtype is not None and dtype != w.dtype:
                raise TypeError(
                    f"a cast of BSMF weights to {dtype}: use a "
                    "floating-point dtype"
                )
            return Weights(
                w.data_bytes if device is None else w.data_bytes.to(device),
                w.shape,
                w.ko,
            )
        raise NotImplementedError(
            f"{func} on BSMF weights: the weights are read by the product "
            "(F.linear) or cast with .to(dtype)"
        )


def _empty_output(rows, cols, device):
    """The buffers of an MF16-A result of rows x cols values (the result of a
    product or an operation) and the reference to them."""
    codes = torch.empty(
        (rows, _c.lib.mf_acts_code_stride(cols, 16)),
        dtype=torch.uint8,
        device=device,
    )
    scales = torch.empty(
        (rows, _c.lib.mf_acts_scale_stride(cols)),
        dtype=torch.uint8,
        device=device,
    )
    return (
        codes,
        scales,
        _c.ActsRef(codes.data_ptr(), scales.data_ptr(), rows, cols, 16, 0),
    )


def _binary(call, a, b, ko):
    if not isinstance(a, Acts) or not isinstance(b, Acts):
        raise TypeError(
            "an operation on MF takes two Acts; cast a float "
            "tensor with Acts.from_float"
        )
    if a.shape != b.shape or a.device != b.device:
        raise ValueError(
            f"operands of shapes {tuple(a.shape)} and "
            f"{tuple(b.shape)} on {a.device} and {b.device}"
        )
    codes, scales, y = _empty_output(_rows(a.shape), a.shape[-1], a.device)
    _c.check(
        call(
            _c.ctypes.byref(a._as_ref()),
            _c.ctypes.byref(b._as_ref()),
            _c.ctypes.byref(y),
            _c.AUTO if ko is None else mf._integer(ko, "ko", -32768, 32767),
            _c.ctypes.byref(_options(a.device)),
        )
    )
    return Acts(codes, scales, 16, y.kx, a.shape)


def add(a, b, ko=None):
    """a + b of two Acts of one shape: exact, rounded once into MF16-A with
    the output scale 2^ko (None: the one under which no result saturates, from
    the largest elements of the operands; that reads a result back, a given ko
    makes the call asynchronous)."""
    return _binary(_c.lib.mf_add, a, b, ko)


def mul(a, b, ko=None):
    """a * b of two Acts of one shape, elementwise: as `add`."""
    return _binary(_c.lib.mf_mul, a, b, ko)


def _functional_linear(x, weight, bias=None):
    if not isinstance(x, Acts) or not isinstance(weight, Weights):
        raise TypeError(
            "F.linear of MF takes Acts and Weights; cast the "
            "float tensor with Acts.from_float, or use "
            "mf.torch.Linear"
        )
    if bias is not None:
        raise NotImplementedError(
            "a bias needs the native MF sum (mf.ops); add it after a cast"
        )
    rows, cols = _rows(x.shape), x.shape[-1]
    out_features = weight.shape[0]
    if cols != weight.shape[1] or x.device != weight.device:
        raise ValueError(
            f"F.linear: {tuple(x.shape)} features against "
            f"weights {tuple(weight.shape)} on {weight.device}"
        )
    codes, scales, y = _empty_output(rows, out_features, x.device)
    ko = (
        _c.AUTO
        if weight.ko is None
        else mf._integer(weight.ko, "ko", -32768, 32767)
    )
    _c.check(
        _c.lib.mf_linear(
            weight.tensor._h,
            _c.ctypes.byref(x._as_ref()),
            _c.ctypes.byref(y),
            ko,
            _c.ctypes.byref(_options(x.device)),
        )
    )
    return Acts(codes, scales, 16, y.kx, x.shape[:-1] + (out_features,))


class _FloatLinear(torch.autograd.Function):
    """A float tensor through a layer of MF: a cast in, the product, a cast
    out; the gradient of the input is dY W (the weights are fixed)."""

    @staticmethod
    def forward(ctx, x, holder, width, kx):
        weight = ctx.weight = holder[0]  # not a tensor argument: fixed
        y = _functional_linear(Acts.from_float(x, width, kx), weight)
        return y._values(x.dtype if x.dtype in _DTYPE_CODES else torch.float32)

    @staticmethod
    def backward(ctx, grad):
        w = ctx.weight._values(
            grad.dtype if grad.dtype in _DTYPE_CODES else torch.float32
        )
        return grad.to(w.dtype) @ w, None, None, None


class Linear(torch.nn.Module):
    """y = x W^T with W in BSMF: the layer of a model. Acts in, Acts out (no
    float on the way); a float tensor in is cast to `width`-bit MF-A with the
    exponent kx, and the result cast back to its dtype, with gradients for the
    input. The BSMF bytes are the buffer `bsmf`, so state_dict() holds them
    and the calibration (kx, ko)."""

    def __init__(self, weights, bias=None, width=16, kx=None, ko=None):
        super().__init__()
        if weights.shape[1] % 32:
            raise ValueError(
                "MF-A needs in_features % 32 == 0, got " f"{weights.shape[1]}"
            )
        self.in_features, self.out_features = weights.shape[1], weights.shape[0]
        self.width, self.kx, self.ko = width, kx, ko
        self.register_buffer("bsmf", weights.data_bytes.detach().clone())
        self.register_buffer(
            "bias", None if bias is None else bias.detach().clone().float()
        )
        self._weights, self._version = None, None

    @classmethod
    def from_linear(cls, linear, width=4, block=16, activations=16):
        """The layer of a torch.nn.Linear: its weight encoded as BSMF of the
        width and block size."""
        w = Weights.from_float(linear.weight, width, block)
        return cls(w, linear.bias, activations)

    @property
    def weight(self):
        """The weights as `Weights`, of the buffer `bsmf` (read again after it
        changed or moved)."""
        version = None if self.bsmf.is_inference() else self.bsmf._version
        key = (version, self.bsmf.device, self.ko)
        if (
            self._weights is None
            or self._weights.data_bytes is not self.bsmf
            or self._version != key
            or version is None
        ):
            self._weights = Weights(
                self.bsmf, (self.out_features, self.in_features), self.ko
            )
            self._version = key
        return self._weights

    def calibrate(self, x, margin=4):
        """Fixes the exponent kx of the activations and the output scale ko
        from a representative input x (a float tensor): afterwards a row gives
        the same output in every batch and the calls are asynchronous. kx is
        that of x lowered by `margin` octaves, ko the bound of the product
        plus one octave. Returns self."""
        x2 = x.detach().reshape(-1, self.in_features)
        self.kx = Acts.from_float(x2, self.width).kx - margin
        a = Acts.from_float(x2, self.width, self.kx)
        probe = Weights(self.bsmf, self.weight.shape, None)
        self.ko = _functional_linear(a, probe).kx + 1
        return self

    def get_extra_state(self):
        return {"kx": self.kx, "ko": self.ko, "width": self.width}

    def set_extra_state(self, state):
        self.kx, self.ko, self.width = state["kx"], state["ko"], state["width"]

    def forward(self, x):
        if isinstance(x, Acts):
            if self.bias is not None:
                raise NotImplementedError(
                    "a bias on MF-A activations needs "
                    "the native MF sum (mf.ops)"
                )
            return _functional_linear(x, self.weight)
        y = _FloatLinear.apply(x, (self.weight,), self.width, self.kx)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, MF{self.width}-A"
            + ("" if self.kx is None else f", kx={self.kx}, ko={self.ko}")
        )


def convert(module, width=4, block=16, activations=16, skip=None):
    """Replaces every torch.nn.Linear of a module (and the module itself) whose
    in_features the formats take (a multiple of the block size and of 32) by a
    `Linear` of BSMF weights, in place; skip(name, linear) -> True keeps a
    layer. Shared modules keep one replacement; skip is evaluated on the
    first path to each nested module. Returns the module (or its replacement)."""

    def eligible(lin):
        return lin.in_features % block == 0 and lin.in_features % 32 == 0

    converted = {}

    def visit(child, name):
        if id(child) in converted:
            return converted[id(child)]
        result = child
        if (
            isinstance(child, torch.nn.Linear)
            and eligible(child)
            and not (name and skip and skip(name, child))
        ):
            result = Linear.from_linear(child, width, block, activations)
        converted[id(child)] = result
        for cname, c in list(result._modules.items()):
            if c is not None:
                full = f"{name}.{cname}" if name else cname
                setattr(result, cname, visit(c, full))
        return result

    return visit(module, "")
