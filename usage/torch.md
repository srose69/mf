# PyTorch integration: mf.torch

`mf.torch` makes the MF formats tensor types of PyTorch. `Acts` (MF8-A and MF16-A) and `Weights` (BSMF) are `torch.Tensor` subclasses that hold the codes, the scale bytes and the bytes of the format on a CPU or a CUDA device. The product runs on that device, on the current CUDA stream, and the output of one layer is the input of the next as it is, with no float tensor in between. `Linear` and `convert` put the kernels into models.

Related pages: [formats.md](formats.md) (the formats), [python.md](python.md) (the package `mf` without PyTorch), [c-api.md](c-api.md), [cpp.md](cpp.md), [cuda.md](cuda.md), [build.md](build.md).

```
pip install "multifloat[torch]"        # torch >= 2.4
```

```python
import torch
import mf.torch as mft

F = torch.nn.functional
torch.manual_seed(0)
lin1, lin2 = torch.nn.Linear(128, 64), torch.nn.Linear(64, 32)
h = torch.randn(4, 128)

w1 = mft.Weights.from_float(lin1.weight, width=4, block=16)
w2 = mft.Weights.from_float(lin2.weight, width=4, block=16)

x = mft.Acts.from_float(h, width=16)       # MF16-A
y = F.linear(x, w1)                        # MF16-A
z = F.linear(y, w2)                        # MF16-A
out = z.to(torch.float32)                  # a cast, as between any two types
print(type(x).__name__, tuple(z.shape), out.dtype)
# Acts (4, 32) torch.float32
```

## Weights

```
mft.Weights.from_float(w, width=4, block=16, device=None, profile="u", steps=None, ko=None)
```

| parameter | meaning |
|---|---|
| `w` | a 2-D float tensor of finite values, `rows x cols`, `cols` a multiple of `block`. float32 and float64 are used as they are, other dtypes go through `.float()`. The gradient is dropped |
| `width`, `block` | the BSMF format: width 4, 6 or 8, block 8, 16 or 32 |
| `device` | the device of the result (`"cpu"`, `"cuda"`, `"cuda:1"`, a `torch.device`); `None`: the device of `w`. The layout of the elements follows it: `kDword` for the CPU, `kLane` for a CUDA device ([formats.md](formats.md#layouts)). The encoder itself runs on the host |
| `profile`, `steps` | as in `mf.Weights.encode`: `"u"`, or `"q"` with a fitted or a given step table ([python.md](python.md#profile-q)) |
| `ko` | the output scale `2^ko` of every product with these weights. `None`: chosen from the operands of each product |

The result is a `Weights` tensor:

| attribute | meaning |
|---|---|
| shape | `(rows, cols)` of the encoded matrix |
| `dtype` | `torch.uint8` (a placeholder: the tensor holds bytes of a format, and torch has no dtype for it) |
| `device` | the device of the bytes |
| `requires_grad` | `False`, always |
| `data_bytes` | the serialized tensor as a 1-D `uint8` tensor on the device ([formats.md](formats.md#serialized-bytes)) |
| `ko` | the output scale, or `None` |
| `tensor` | the `mf.Weights` of the library for these bytes ([python.md](python.md)); it is built from the bytes (a copy to the host) the first time it is needed if the tensor was not created by `from_float` |

What a `Weights` tensor supports:

| operation | result |
|---|---|
| `F.linear(acts, weights)` | the product, see [Product](#product) |
| `weights.to(dtype)`, `.float()`, `.half()`, `.bfloat16()` | the values as a plain float32, float16 or bfloat16 tensor of shape `(rows, cols)` |
| `weights.to(device)`, `.cpu()`, `.cuda()` | the bytes on the other device (a tensor in the other layout runs, see [formats.md](formats.md#layouts)) |
| `detach()`, `clone()`, `copy.deepcopy`, `torch.save` / `torch.load` | copies of the bytes |

Everything else raises `NotImplementedError`: arithmetic, `.T`, `@`, indexing, reductions. A cast to a non-float dtype or to float64 raises `TypeError`.

## Acts

```
mft.Acts.from_float(x, width=16, kx=None)
```

| parameter | meaning |
|---|---|
| `x` | a float32, float16 or bfloat16 tensor on a CPU or a CUDA device; other dtypes (float64, integers) are converted with `.float()` (float64 rounds to float32). The shape is arbitrary: the last dimension is the features and must be a multiple of 32; the other dimensions are rows. A 1-D tensor is one row. The tensor is made contiguous |
| `width` | 16 (MF16-A, the default) or 8 (MF8-A) |
| `kx` | the exponent of the tensor. `None`: the exponent that puts the smallest nonzero block at scale byte 0, found from the data (the tensor is read back, a synchronization on CUDA). An integer: that exponent, so that a row gives the same bytes in every batch and the call does not synchronize |

The encoding runs on the device of `x` and gives the same bytes as the host encoder. The result is not connected to the graph of `x`: no gradient flows through `from_float`.

An `Acts` tensor:

| attribute | meaning |
|---|---|
| shape | the shape of `x` |
| `dtype` | `torch.uint8` (MF8-A) or `torch.int16` (MF16-A): placeholders, as for `Weights` |
| `device` | the device of the codes |
| `requires_grad` | `False`, always; `requires_grad_()` raises `RuntimeError` |
| `width` | 8 or 16 |
| `kx` | the exponent of the tensor |
| `codes`, `scales` | 2-D `uint8` tensors on the device: `rows` rows of the codes (`align16(cols · width / 8)` bytes each) and of the scale bytes (`align16(cols / 32)` each) ([formats.md](formats.md#serialized-bytes)) |

The tensor is a wrapper: its storage is `codes` and `scales`, and `numpy()` does not apply to it (cast to float first). An `Acts` with zero rows cannot be created: `from_float` raises `mf.MFError`.

What an `Acts` tensor supports:

| operation | result |
|---|---|
| `F.linear(acts, weights)` | the product, an `Acts` MF16-A |
| `acts + acts2`, `acts * acts2` | the exact operations of `mf.ops`, an `Acts` MF16-A ([Operations on activations](#operations-on-activations)) |
| `.to(dtype)`, `.float()`, `.half()`, `.bfloat16()` | the values as a plain tensor of that float dtype (a cast). A float64 target or an integer target raises `TypeError` |
| `.to(device)`, `.cpu()`, `.cuda()` | the codes and scale bytes on that device |
| `detach()`, `clone()`, `contiguous()`, `copy.deepcopy`, `torch.save` / `torch.load` | copies |
| `view`, `reshape` | only when the last dimension stays the same and the number of elements is unchanged; `-1` is allowed. Otherwise `NotImplementedError` |
| `acts[i]`, `acts[i:j]` | for a 2-D tensor: an integer index along dim 0 gives a 1-D `Acts` (one row), a slice with step 1 gives an `Acts`. For tensors of 3 or more dimensions, and for a slice with a step other than 1, `NotImplementedError` |
| `torch.cat([a, b, ...])` along dim 0 | the operands must be `Acts` of the same width, the same `kx` and the same trailing shape, otherwise `ValueError`. Along any other dimension, `NotImplementedError` |
| `shape`, `size()`, `dim()`, `numel()`, `len()`, `device`, `repr()` | metadata |

Every other operation raises `NotImplementedError`: there is no silent trip through float. This includes adding or multiplying a scalar or a float tensor, subtraction, `torch.add(a, b, alpha=...)`, `relu`, `sum`, `mm`, `transpose`, `stack`, `flatten` (it merges the last dimension) and `torch.equal`. Cast with `.to(torch.float32)` first when a float operation is wanted.

Row indices can be negative; an index outside the tensor raises `IndexError`.
Slice bounds follow Python rules, including negative and out-of-range bounds.
An empty slice has zero rows and can be cast to float.

## Product

```
torch.nn.functional.linear(acts, weights)
```

Computes `Y = X W^T` for an `Acts` `x` of shape `(..., K)` and a `Weights` `w` of shape `(M, K)`: an `Acts` MF16-A of shape `(..., M)` on the same device. The leading dimensions are rows. The sum is exact and rounded once ([formats.md](formats.md#outputs)).

- The output exponent is `kx = ko`: `weights.ko` when it is set, otherwise the value chosen from the operands (the bound of the product: it reads the activations back and waits for the stream). With `ko` given and `kx` given in `Acts.from_float`, the call is asynchronous on CUDA.
- A given `ko` that is too small saturates the largest outputs; there is no error ([formats.md](formats.md#outputs)).
- The shapes, the operand types and the devices are checked: `x` and `w` must be on the same device (the same index as well) and `K` must match, otherwise `ValueError`. `K` must be a multiple of 32 ([formats.md](formats.md#limits-and-alignment)).
- `F.linear(acts, weights, bias)` with a bias raises `NotImplementedError`: the bias needs the native MF sum. Add it after a cast.
- `F.linear(acts, plain_tensor)` raises `TypeError`. `F.linear(plain_tensor, weights)` raises `NotImplementedError`. Use `mf.torch.Linear` for a float input.
- An output whose `M` is not a multiple of 32 can be cast to float but cannot be an operand of the next product or of an operation: `mf.MFError` (status 1).

```python
yf = y.to(torch.float32)
ref = h @ w1.to(torch.float32).T
print(yf.shape, float((yf - ref).abs().max()) < 1e-2)
# torch.Size([4, 64]) True
```

## Operations on activations

```
mf.ops.add(a, b, ko=None)       # also a + b
mf.ops.mul(a, b, ko=None)       # also a * b
```

(`mf.torch.add` and `mf.torch.mul` are the same functions.) Elementwise, exact on the integers of the elements, rounded once into MF16-A with the output scale `2^ko`.

| parameter | meaning |
|---|---|
| `a`, `b` | two `Acts` of the same shape on the same device, in any pair of widths (MF8-A, MF16-A) |
| `ko` | the output scale. `None`: the one under which no result can saturate, from the order of magnitude of the largest element of each operand (a sum: the larger plus one; a product: the sum of the two); it reads the operands back and waits. A given `ko` makes the call asynchronous |

- A non-`Acts` operand raises `TypeError`; a shape or device mismatch raises `ValueError`.
- A sum of operands whose exponents (`kx` minus the `h` of the format) differ by more than 64 raises `mf.MFError`. A product has no such limit.
- The operands need `cols % 32 == 0` (the last dimension), as for the product.
- The result has `kx = ko`.

```python
import mf.ops

s = mf.ops.add(x, x)
p = x * x
print(type(s).__name__, tuple(s.shape), s.width, p.width)
# Acts (4, 128) 16 16
```

## Linear

```
mft.Linear(weights, bias=None, width=16, kx=None, ko=None)
mft.Linear.from_linear(linear, width=4, block=16, activations=16)
```

`Linear` is the layer for models: `y = x W^T` with the weights in BSMF. It is a `torch.nn.Module` with no parameters.

`Linear(...)` takes a `Weights` tensor. Here `width` is the width of the activations (8 or 16), not that of the weights, and `kx` and `ko` are the exponent and output scale described below. `in_features` must be a multiple of 32 (`ValueError` otherwise). The layer copies the bytes of the weights; `ko` of the `Weights` tensor is not used, the `ko` of the layer is.

`Linear.from_linear(linear, width, block, activations)` encodes the weight of a `torch.nn.Linear` (on the device of the weight) as BSMF of `width` bits with blocks of `block` and returns a layer with MF-A activations of `activations` bits. The bias is carried over.

Layers can be created inside `torch.inference_mode()`. Their weights are read
again on each call because inference tensors have no version counter.
`load_state_dict` invalidates cached weights both when copying buffers and
when replacing them with `assign=True`.

| member | meaning |
|---|---|
| `in_features`, `out_features`, `width`, `kx`, `ko` | the sizes, the activation width and the calibration (`None` until set) |
| buffer `bsmf` | the BSMF bytes, a 1-D `uint8` tensor; it follows `.to()`, `.cuda()`, `.cpu()` |
| buffer `bias` | the bias as float32, or `None`. A buffer, not a parameter |
| `weight` | the `Weights` tensor of the buffer, rebuilt when the buffer, its device or `ko` changes |
| `state_dict()` | `bsmf`, `bias` and an extra state `{kx, ko, width}`; `load_state_dict` restores them. `torch.load(..., weights_only=True)` reads it |
| `calibrate(x, margin=4)` | see below; returns the layer |

`forward(x)` depends on the input:

| input | behavior |
|---|---|
| `Acts` | the product, an `Acts` MF16-A; no float on the way. A layer with a bias raises `NotImplementedError` for an `Acts` input |
| a float tensor (float32, float16, bfloat16, other dtypes via float32) | a cast in (`Acts.from_float` with the width and `kx` of the layer), the product, a cast out to the dtype of the input (float32 for other dtypes); then the bias, added in float. Any number of leading dimensions |

### Calibration

Without calibration the exponent `kx` is chosen from every input and `ko` from every product, which reads data back. After `layer.calibrate(x)` with a representative float tensor `x`, `kx` is the exponent of `x` lowered by `margin` octaves and `ko` is the output scale of the product of `x` (the bound of the product) plus one octave. The layer then gives the same output for a row in every batch, and its calls are asynchronous. Activations much larger than the calibration data can saturate; there is no error. `kx` and `ko` are saved in the `state_dict`.

### Gradients

The weights are fixed. For a float input the layer is differentiable with respect to the input: the gradient is `dX = dY W`, with `W` the decoded weights in the dtype of the gradient. The activation and output roundings are treated as identity. The bias and the weights get no gradient (they are buffers). An `Acts` input builds no graph.

| object | gradient |
|---|---|
| `Weights`, `Acts` | none; `requires_grad` is `False` |
| `Acts.from_float`, `.to(dtype)` of an `Acts` | none: the result is disconnected |
| `Linear` with a float input | `dX = dY W` |
| `Linear` with an `Acts` input | no graph |
| `F.linear(acts, weights)` | no graph |

```python
layer = mft.Linear.from_linear(torch.nn.Linear(128, 64), width=4, block=16)
xf = torch.randn(4, 128, requires_grad=True)
layer(xf).sum().backward()
w_dec = layer.weight.to(torch.float32)
print(torch.allclose(xf.grad, torch.ones(4, 64) @ w_dec, atol=1e-5))
# True
```

## convert

```
mft.convert(module, width=4, block=16, activations=16, skip=None)
```

Replaces in place every `torch.nn.Linear` of `module` (nested modules included) by `Linear.from_linear(layer, width, block, activations)` and returns the module. If `module` is itself a `torch.nn.Linear`, the replacement is returned.

- A layer is replaced only if `in_features` is a multiple of `block` and of 32. Other layers stay as they are.
- `skip(name, linear)` is called for each eligible layer of the nested modules with its dotted name and returns `True` to keep it; it is not applied when `module` itself is the layer.
- The weights are encoded on the device of each layer's weight.

Shared modules keep one replacement: all attributes that referenced the same
linear layer reference the same converted layer. For a shared layer, `skip` is
evaluated once, using its first path in module registration order.

```python
model = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
model = mft.convert(model, width=4, block=16)
print([type(m).__name__ for m in model])
# ['Linear', 'ReLU', 'Linear']
print(model(torch.randn(2, 128)).shape)
# torch.Size([2, 32])
```

The ReLU runs on float tensors (the `Linear` casts out), so a converted model keeps its float activation functions, norms and softmax; the products are the layers of MF.

## Devices, streams and dtypes

- Tensors live on a CPU or on a CUDA device. The device of a call is the device of the tensors (with its index); the current CUDA device of the process is left as it was.
- Calls on CUDA run on the current stream of the tensor's device (`torch.cuda.current_stream(index)`), so they are ordered with the other torch operations of that stream. The outputs are allocated by the torch allocator.
- A call with the exponents given (`kx` of `Acts.from_float`, `ko` of the product and of the operations, as through `Weights.ko`, `Linear.calibrate`) does not synchronize. A call that has to choose an exponent from the data reads a result back and waits for the stream.
- A `Weights` tensor on a CUDA device is in three places: the `data_bytes` tensor in the torch allocator, a copy of the bytes in host memory held by the library handle, and the copy that the library makes on the device at the first product. The last one is allocated outside the torch allocator, so it does not appear in `torch.cuda.memory_allocated()`.
- Input dtypes: float32, float16, bfloat16 as they are; others through float32. Cast targets: float32, float16, bfloat16.
- The results are the same bits on the CPU and on CUDA, and on different CUDA devices.

## Errors

| exception | when |
|---|---|
| `ValueError` | `Acts.from_float`: the last dimension is not a multiple of 32, or `width` is not 8 or 16. `Weights.from_float` and `mf.Weights.encode`: the tensor is not 2-D. `F.linear` and `mf.ops`: the features, shapes or devices do not match. `cat` of `Acts` of different formats, exponents or features. `Linear`: `in_features % 32 != 0` |
| `TypeError` | a cast to a dtype that is not float32, float16 or bfloat16. `F.linear` with a plain weight. `mf.ops` with an operand that is not `Acts` |
| `NotImplementedError` | every operation on `Acts` and `Weights` that is not listed above; a bias in `F.linear` or in `Linear` with an `Acts` input; reshapes that change the last dimension |
| `RuntimeError` | `requires_grad_()` on an `Acts` or a `Weights`; `numpy()` |
| `mf.MFError` | the library refused the call: a width or block that does not fit, NaN or infinity in the input, an invalid step table, zero rows, an `Acts` operand with `cols % 32 != 0`, an `mf.ops.add` whose exponents differ by more than 64, an error of the CUDA runtime ([python.md](python.md#errors)) |

NaN or infinity in `Acts.from_float` raises `mf.MFError` for `kx=None` on both devices, and for a given `kx` on the CPU. On CUDA with a given `kx` the values are not checked, and the code of a non-finite value is not defined; give finite input.

## Tests

`tests/python/t_torch.py` (ctest `python_t_torch`) checks `mf.torch`: the encoders against the host encoders of `mf`; `F.linear` against `mf.gemm`, and a chain of layers (the output of one as the input of the next), on the CPU and on CUDA with the same bits; the casts, views, `select`, `slice` and `cat`; that the unsupported operations raise; `Linear` with float and `Acts` inputs and its gradients; `state_dict` with the calibration; that a call on another CUDA device leaves the current device as it was. Run it with

```
MF_LIBRARY=<build>/libmf.so PYTHONPATH=python python3 tests/python/t_torch.py
```

The tests of the package without PyTorch are in `tests/python/t_package.py` (ctest `python_t_package`).
