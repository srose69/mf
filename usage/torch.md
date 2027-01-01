# PyTorch integration: mf.torch

`mf.torch` makes the MF formats tensor types of PyTorch. `Acts` (MF8-A and MF16-A) holds codes and scale bytes on the execution device. `Weights` (BSMF) keeps serialized bytes on the CPU and uploads the working layout on first use. The product runs on the execution device and uses the current CUDA stream. The output of one layer can feed the next as `Acts`. `Linear` and `convert` put the kernels into models.

Related pages: [formats.md](formats.md) (the formats), [python.md](python.md) (the package `mf` without PyTorch), [c-api.md](c-api.md), [cpp.md](cpp.md), [cuda.md](cuda.md), [build.md](build.md).

```
pip install "multifloat[torch]"        # torch >= 2.4
```

```python
import torch
import mf.torch as mft

F = torch.nn.functional
torch.manual_seed(0)
lin1 = torch.nn.Linear(128, 64, bias=False)
lin2 = torch.nn.Linear(64, 32, bias=False)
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
| `device` | the device on which the weights are used |
| `requires_grad` | `False`, always |
| `data_bytes` | the serialized tensor as a 1-D `uint8` tensor on the CPU ([formats.md](formats.md#serialized-bytes)) |
| `ko` | the output scale, or `None` |
| `tensor` | the `mf.Weights` of the library for these bytes, created on first use unless `from_float` already created it ([python.md](python.md)) |

What a `Weights` tensor supports:

| operation | result |
|---|---|
| `F.linear(acts, weights)` | the product, see [Product](#product) |
| `weights.to(dtype)`, `.float()`, `.half()`, `.bfloat16()` | the values as a plain float32, float16 or bfloat16 tensor of shape `(rows, cols)` |
| `weights.to(device)`, `.cpu()`, `.cuda()` | select the execution device and share the serialized bytes on the CPU. CUDA repacks `kDword` to `kLane` when uploading the payload. The CPU uses the scalar reference path for `kLane` ([formats.md](formats.md#layouts)) |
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
| `kx` | the exponent of the tensor. `None`: the exponent that puts the smallest nonzero block at scale byte 0, found from the data with a readback on CUDA. An integer fixes the exponent, so a row gives the same bytes in every batch and encoding skips that readback |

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
| `acts / acts2`, `acts ** acts2`, `torch.sigmoid`, `tanh`, `exp`, `exp2`, `log2`, `sqrt`, `rsqrt`, `F.silu` (`nn.SiLU`), `F.gelu(approximate="tanh")`, softmax over the last dimension | the functions of `mf.ops`, an `Acts` MF16-A |
| `.to(dtype)`, `.float()`, `.half()`, `.bfloat16()` | the values as a plain tensor of that float dtype (a cast). A float64 target or an integer target raises `TypeError` |
| `.to(device)`, `.cpu()`, `.cuda()` | the codes and scale bytes on that device |
| `detach()`, `clone()`, `contiguous()`, `copy.deepcopy`, `torch.save` / `torch.load` | copies |
| `view`, `reshape` | only when the last dimension stays the same and the number of elements is unchanged; `-1` is allowed. Otherwise `NotImplementedError` |
| `acts[i]`, `acts[:, -1:, :]`, `acts.select(dim, i)` | select or slice any leading dimension. An integer index removes that dimension. Slices accept positive steps. A full slice of the feature dimension is allowed |
| `torch.cat([a, b, ...], dim=dim)` | concatenate along any leading dimension, including a negative axis such as `-2` for tokens. Width, `kx`, device and the other dimensions must match |
| `shape`, `size()`, `dim()`, `numel()`, `len()`, `device`, `repr()` | metadata |

Every other operation raises `NotImplementedError`: there is no silent trip through float. This includes adding or multiplying a scalar or a float tensor, subtraction, `torch.add(a, b, alpha=...)`, the erf form of `F.gelu`, softmax over another dimension, `relu`, `sum`, `mm`, `transpose`, `stack`, `flatten` (it merges the last dimension) and `torch.equal`. Cast with `.to(torch.float32)` first when a float operation is wanted.

Row indices can be negative; an index outside the tensor raises `IndexError`.
Slice bounds follow Python rules, including negative and out-of-range bounds.
An empty slice has zero rows and can be cast to float.
Slices that leave gaps between rows pack the selected codes and scale bytes
into contiguous buffers for the next kernel.

## Product

```
torch.nn.functional.linear(acts, weights)
```

Computes `Y = X W^T` for an `Acts` `x` of shape `(..., K)` and a `Weights` `w` of shape `(M, K)`: an `Acts` MF16-A of shape `(..., M)` on the same device. The leading dimensions are rows. The sum is exact and rounded once ([formats.md](formats.md#outputs)).

- The output exponent is `kx = ko`: `weights.ko` when it is set, otherwise the value chosen from the operands (the bound of the product: it reads the activations back and waits for the stream). With `ko` given and `kx` given in `Acts.from_float`, the call is asynchronous on CUDA.
- A given `ko` that is too small saturates the largest outputs; there is no error ([formats.md](formats.md#outputs)).
- The shapes, the operand types and the devices are checked: `x` and `w` must be on the same device (the same index as well) and `K` must match, otherwise `ValueError`. `K` must be a multiple of 32 ([formats.md](formats.md#limits-and-alignment)).
- `F.linear(acts, weights, bias)` with a bias raises `NotImplementedError`: the bias needs the native MF sum. Add it after a cast.
- `F.linear(acts, plain_tensor)` and `F.linear(plain_tensor, weights)` raise `TypeError`. Use `mf.torch.Linear` for a float input.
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

(`mf.torch.add` and `mf.torch.mul` expose the same operations.) Elementwise, exact on the integers of the elements, rounded once into MF16-A with the output scale `2^ko`.

| parameter | meaning |
|---|---|
| `a`, `b` | two `Acts` of the same shape on the same device, in any pair of widths (MF8-A, MF16-A) |
| `ko` | the output scale. `None`: the one under which no result can saturate, from the order of magnitude of the largest element of each operand (a sum: the larger plus one; a product: the sum of the two). CUDA waits for the peak readback. An explicit `ko` skips it |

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

### Activations and norms

```
mf.ops.swiglu(gate, up, ko=None)          # silu(gate) * up, one rounding
mf.ops.rms_norm(x, gain, eps=1e-6, ko=None)
mf.ops.softmax(x, ko=None)                # over the last dimension
mf.ops.silu(x), sigmoid, tanh, gelu       # gelu: the tanh form
mf.ops.exp(x), exp2, log2, sqrt, rsqrt
mf.ops.div(x, y), pow(x, y)
```

`F.rms_norm(x, (x.shape[-1],), weight=gain, eps=1e-6)` also runs natively.
The weight can be an `Acts` gain or `None` for unit gains. With `eps=None`,
PyTorch calls use the epsilon of float32. `mf.ops.rms_norm` defaults to
`1e-6`.

Each is also in `mf.torch`. The operands are `Acts` of one shape on one device (`cols % 32 == 0`); `gain` of `rms_norm` is an `Acts` of one row, the features of `x`. The result is an `Acts` MF16-A rounded once, the same bits on the CPU and on CUDA. Nonlinear functions use deterministic integer approximations. `ko=None` chooses the output scale from the results: the function runs twice and waits for the stream on CUDA. An explicit `ko` skips the peak pass and its readback. Outside the domain (`log2` or `sqrt` of a negative value, `0 / 0`) an element is 0; `x / 0` saturates with the sign of `x`, `log2(0)` to the largest negative magnitude, and `rsqrt(0)` to the largest positive magnitude. The operations have no gradients.

A transformer feed-forward block that takes and returns `Acts`. Construct
the projections with `bias=False` so they can take `Acts` directly.

```python
class Block(torch.nn.Module):
    def __init__(self, gain, gate, up, down):   # Acts, then mft.Linear
        super().__init__()
        self.register_buffer("gain", gain)
        self.gate, self.up, self.down = gate, up, down
        self.ko_norm = self.ko_swiglu = self.ko_add = None

    def forward(self, x):                        # x: Acts
        h = mf.ops.rms_norm(x, self.gain, ko=self.ko_norm)
        z = mf.ops.swiglu(self.gate(h), self.up(h), ko=self.ko_swiglu)
        return mf.ops.add(x, self.down(z), ko=self.ko_add)

    def calibrate(self, x, margin=1):              # representative Acts
        self.ko_norm = mf.ops.rms_norm(x, self.gain).kx + margin
        h = mf.ops.rms_norm(x, self.gain, ko=self.ko_norm)
        for layer in (self.gate, self.up):
            layer.ko = None
            layer.ko = layer(h).kx + margin
        gate, up = self.gate(h), self.up(h)
        self.ko_swiglu = mf.ops.swiglu(gate, up).kx + margin
        z = mf.ops.swiglu(gate, up, ko=self.ko_swiglu)
        self.down.ko = None
        self.down.ko = self.down(z).kx + margin
        self.ko_add = mf.ops.add(x, self.down(z)).kx + margin
        return self
```

Calibrate on a representative batch using the same input `kx` as inference.
Each probe chooses a scale from its data, then the next operation sees the
result at the fixed scale. `margin=1` gives one octave of headroom per
operation. Check the fixed scales on held-out inputs and increase the margin
where outputs saturate. Save the three `Block` scale attributes alongside
its state dict, or add them to the block's extra state. The projection scales
are already in each `Linear` state dict.

## Linear

```
mft.Linear(weights, bias=None, width=16, kx=None, ko=None)
mft.Linear.from_linear(linear, width=4, block=16, activations=16)
```

`Linear` is the layer for models: `y = x W^T` with the weights in BSMF. It is a `torch.nn.Module` with no parameters.

`Linear(...)` takes a `Weights` tensor. Here `width` is the width of the activations (8 or 16), not that of the weights, and `kx` and `ko` are the exponent and output scale described below. `in_features` must be a multiple of 32 (`ValueError` otherwise). The layer copies the bytes of the weights; `ko` of the `Weights` tensor is not used, the `ko` of the layer is.

`Linear.from_linear(linear, width, block, activations)` encodes the weight of a `torch.nn.Linear` (on the device of the weight) as BSMF of `width` bits with blocks of `block` and returns a layer with MF-A activations of `activations` bits. The bias is carried over.

`Linear` keeps a versioned CPU buffer for its serialized weights, including
when constructed in `torch.inference_mode()`. `load_state_dict` invalidates
cached weights when copying buffers and when replacing them with `assign=True`.
It accepts older checkpoints with a CUDA `bsmf` buffer and stores it on the CPU.

| member | meaning |
|---|---|
| `in_features`, `out_features`, `width`, `kx`, `ko` | the sizes, the activation width and the calibration (`None` until set) |
| buffer `bsmf` | the BSMF bytes, a 1-D `uint8` tensor on the CPU. `.to()`, `.cuda()` and `.cpu()` select the execution device |
| buffer `bias` | the bias as float32, or `None`. A buffer, not a parameter |
| `weight` | the `Weights` tensor of the buffer. A change to `ko` reuses the packed weights |
| `state_dict()` | `bsmf`, `bias` and an extra state `{kx, ko, width}`; `load_state_dict` restores them. `torch.load(..., weights_only=True)` reads it |
| `calibrate(x, margin=4)` | see below; returns the layer |

`forward(x)` depends on the input:

| input | behavior |
|---|---|
| `Acts` | the product, an `Acts` MF16-A; no float on the way. A layer with a bias raises `NotImplementedError` for an `Acts` input |
| a float tensor (float32, float16, bfloat16, other dtypes via float32) | a cast in (`Acts.from_float` with the width and `kx` of the layer), the product, a cast out to the dtype of the input (float32 for other dtypes); then the bias, added in float. Any number of leading dimensions |

`convert` preserves bias for the float-input path. For a projection with
bias in an otherwise native block, pass float input to that projection or
cast the output of a bias-free product to float before adding the bias.

### Calibration

Without calibration the exponent `kx` is chosen from every input and `ko` from every product, which reads data back. After `layer.calibrate(x)` with a representative float tensor `x`, `kx` is the exponent of `x` lowered by `margin` octaves and `ko` is the output scale of the product of `x` (the bound of the product) plus one octave. The layer then gives the same output for a row in every batch and skips the scale readbacks. Activations much larger than the calibration data can saturate. `kx` and `ko` are saved in the `state_dict`.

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
- Each layer uses the device of its original weight. The CPU encoder chooses the serialized layout for that device.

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
- Fixed `kx` and `ko` avoid scale readback. Warm up each execution device and stream at the intended shape before asynchronous inference. First use can upload weights and allocate workspace, and a larger shape can grow that workspace. Automatic scales read a result back and wait for the stream.
- Serialized weights and the library handle's copy live on the CPU. On first use the library uploads one working copy per handle and CUDA device. This payload and its lookup tables are allocated outside PyTorch and do not appear in `torch.cuda.memory_allocated()`.
- Input dtypes: float32, float16, bfloat16 as they are; others through float32. Cast targets: float32, float16, bfloat16.
- The results are the same bits on the CPU and on CUDA, and on different CUDA devices.

## torch.compile

`mf.torch` runs in eager mode. `torch.compile` tracing is unsupported: in
PyTorch 2.7.1, a fixed-scale product and activation fail at tensor metadata or
the `ctypes` call even with `backend="eager"`.

## CUDA Graphs

The Python linear path uses `mf_linear`; its cached workspace rejects capture.

The C++ CUDA API has `LinearWorkspaceBytes` and caller-owned `LinearWorkspace`
overloads for BSMF and MFW linear products. Prepare weights and storage before
capture, use fixed scales, and retain all buffers through graph replay and
stream completion. See
[CUDA workspaces](cuda.md#mf-a-tensors-in-device-memory) and [TODO.md](../TODO.md).

## Errors

| exception | when |
|---|---|
| `ValueError` | `Acts.from_float`: the last dimension is not a multiple of 32, or `width` is not 8 or 16. `Weights.from_float` and `mf.Weights.encode`: the tensor is not 2-D. `F.linear` and `mf.ops`: the features, shapes or devices do not match. `cat` of `Acts` of different formats, exponents or features. `Linear`: `in_features % 32 != 0` |
| `TypeError` | a cast to a dtype that is not float32, float16 or bfloat16. `F.linear` with a plain weight. `mf.ops` with an operand that is not `Acts` |
| `NotImplementedError` | every operation on `Acts` and `Weights` that is not listed above; a bias in `F.linear` or in `Linear` with an `Acts` input; reshapes that change the last dimension |
| `RuntimeError` | `requires_grad_()` on an `Acts` or a `Weights`; `numpy()` |
| `mf.MFError` | the library refused the call: a width or block that does not fit, NaN or infinity in the input, an invalid step table, zero rows, an `Acts` operand with `cols % 32 != 0`, an `mf.ops.add` whose exponents differ by more than 64, an error of the CUDA runtime ([python.md](python.md#errors)) |

NaN or infinity in `Acts.from_float` raises `mf.MFError` for `kx=None` on both devices, and for a given `kx` on the CPU. On CUDA with a given `kx` the values are not checked, and the code of a non-finite value is not defined; give finite input.

## MF tensors as weights

`mf.Tensor` ([python.md](python.md#tensor)) is the weight of `F.linear` too: `F.linear(acts, tensor)` with `acts` an `Acts` gives the exact product of the decoded values, rounded once to MF16-A. It is the product of `mf_tensor_linear`: the tensor lives in memory of the library and the product runs on the device of `acts` (the tensor is copied to a device on its first product there). A tensor with blocks runs on the CPU only; on a CUDA device it raises `mf.MFError`. The output scale is chosen from the result (`ko` of `None`: the call reads it back and waits). `bias` is not supported, and the tensor has no other operations: they raise `TypeError`. A tensor is not a PyTorch tensor, so `Linear`, `convert` and `state_dict` do not take it.

## Examples

The scripts in [examples/](../examples/) run a model of the Llama architecture
(the configuration of Llama 3.2 1B, 3.2 3B or 3.1 8B with `--config`: grouped-query
attention, RoPE with Llama 3 scaling, RMSNorm, SwiGLU) on random weights. The
weights are a stand-in for a checkpoint, so what they show is the datapath, its
cost and what a format loses, not the quality of a trained model. Every script
takes `--device cpu` or `--device cuda:N`, and `--layers 2` is a quick run. The
shared model and the formats are in
[examples/llama_model.py](../examples/llama_model.py).

A format is named by a string: `bsmf4:8` (BSMF weights, 4 bits, blocks of 8),
`mf6u:32` (a general [`mf.Tensor`](python.md#tensor) with a multiplier per 32
values; `mf8u:0` has none) or the name of a type of llama.cpp (`q4_K`, `q6_K`,
`q8_0`, `nvfp4`, ...), which needs `--llama-bin`, the binary of a llama.cpp
build or its directory: the quantizers and the kernels come from the
libggml-base and backend libraries beside it. The formats of MF run on MF-A
activations of 16 or 8 bits (`--acts`); MF8-A is what the inputs of the products
are rounded to through float, an explicit cast. RoPE and attention
(`F.scaled_dot_product_attention`) run in float between two explicit casts in
every format, because MF has no product of two activation tensors yet.

- [examples/forward.py](../examples/forward.py) is the prefill of the model in
  one format (`--format bsmf6:16`, `--acts 16`). The norms, products, SwiGLU and
  residual sums are kernels of the library, on the CUDA device when there is
  one. The weights are quantized layer by layer on the host; the time printed is
  that of the layers.
- [examples/compare.py](../examples/compare.py) runs the same model in several
  formats (`--formats bsmf4:8,mf4u:32,q4_K,nvfp4`) and in float, and prints the
  difference of the hidden states from float after every layer, and a table of
  bits per weight, quantization time, time of the products, and the difference
  of the hidden state, of the logits and of the predicted token from float.
  `--llama-device` picks the backend of ggml.
- [examples/bench.py](../examples/bench.py) measures the products of a linear
  layer in the given formats for the matrix shapes of the model (`--shapes`
  gives others) with resident weights and without attention, for a decode
  (1 token) and a prefill (128, `--tokens 1,128`): microseconds per product,
  Gop/s and GB/s of weights read. It times the public call `F.linear(acts, weights)` for
  MF and the graph of the products in the backend of ggml for llama.cpp; the
  docstring says what each one includes.
- [examples/train.py](../examples/train.py) trains a small classifier with float
  master weights that are encoded at every forward: the backward pass is a
  straight-through estimator written in the script (not an exact derivative of
  rounding, and not a gradient of the native operations), after which the
  trained weights are served by `Linear`.

## Tests

`tests/python/t_torch.py` (ctest `python_t_torch`) checks `mf.torch`: the encoders against the host encoders of `mf`; `F.linear` against `mf.gemm`, and a chain of layers (the output of one as the input of the next), on the CPU and on CUDA with the same bits; the casts, views, `select`, `slice` and `cat`; that the unsupported operations raise; `Linear` with float and `Acts` inputs and its gradients; `state_dict` with the calibration; that a call on another CUDA device leaves the current device as it was. Run it with

```
MF_LIBRARY=<build>/libmf.so PYTHONPATH=python python3 tests/python/t_torch.py
```

The tests of the package without PyTorch are in `tests/python/t_package.py` (ctest `python_t_package`).
