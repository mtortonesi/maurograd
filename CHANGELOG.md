# Changelog

All notable changes to Maurograd are documented here. The project follows
[Semantic Versioning](https://semver.org/); before 1.0, a minor version bump
(0.1 → 0.2) may include breaking changes.

The `maurograd` and `maurograd-mlx` gems are released together, at the same
version.

## [Unreleased]

### Added

- YARD tags (`@param`, `@return`, `@raise`) on every public method in `lib/`,
  with the types and shapes of arguments and results; the prose that listed
  arguments became tags. The ops share one description of the op protocol
  (on `Maurograd::Ops` and `Ops::Add#forward`/`#backward`), and the MLX
  backend's methods refer to the CPU backend's, which documents the backend
  interface. `.yardopts`, and YARD as a development dependency.

- RBS signatures of the public API, in `sig/maurograd.rbs` (shipped in
  maurograd) and `sig/maurograd_mlx.rbs` (in maurograd-mlx). They declare
  the contracts the pieces share as interfaces: `Backends::_NativeArray`
  (what every backend's arrays support), `Backends::_Backend` (the backend
  interface, which `Backends::CPU` and `Backends::MLX` extend) and
  `Ops::_Op` (what every op does). Numo publishes no signatures, so the
  Numo classes they name are declared, without methods.
- `bake documentation` (every public object documented, no YARD warnings),
  `bake signatures` (`rbs validate`, and a signature for every public
  method) and `bake signatures_test` (the test suite with every call
  checked against its signature, through `rbs/test`). CI runs all three;
  RBS is a development dependency.

### Changed

- Breaking: `Backends::CPU.name` and `Backends::MLX.name` are now
  `backend_name` (`Tensor#device` is unchanged). They overrode Ruby's
  `Module#name`, so `Backends::CPU.name` returned `:cpu` instead of
  `"Maurograd::Backends::CPU"`, which broke tools that rely on it, such as
  RBS's runtime checker.

### Fixed

- The `Optim::EMA` example saved the averaged model with a `model.save`
  method that doesn't exist; it now uses `SafeTensors.save(model.state_dict, ...)`.

## [0.3.0] - 2026-11-29

### Added

- `Maurograd.solve(a, b)` and `Tensor#solve(b)` (`Ops::Solve`): the
  solution of a linear system, for a square matrix and a vector or a
  matrix right-hand side; and `Tensor#logdet` (`Ops::LogDet`), log |det A|.
  Both are differentiable in every input, on 2D matrices, and are what a
  Gaussian with a full covariance needs. Backend methods `solve`, `inv`
  and `logdet`; on MLX they run on the CPU, where MLX implements them.
- `Layers::ConvTranspose2D` and `Tensor#conv_transpose2d`
  (`Ops::ConvTranspose2D`): transposed convolution, with `stride`,
  `padding` and `output_padding`, and weights `[Cin, Cout, Kh, Kw]` as in
  PyTorch; the upsampling layer of convolutional decoders and GAN
  generators. On the CPU it is a new C entry point,
  `Ext.conv_transpose2d_forward`, which runs the convolution's input-
  gradient path (GEMM + col2im); its backward reuses the convolution
  kernels. On MLX it uses MLX's own transposed convolution.
- `Layers::Reshape`, the inverse of `Flatten`: reshapes each sample,
  keeping the batch axis, e.g. `Reshape.new(64, 7, 7)` in a decoder.
- `Layers::GroupNorm` (Wu and He, 2018) and `Ops::GroupNorm`: normalizes
  each sample's groups of channels, with a per-channel scale and shift;
  the same in training and evaluation. Backend methods
  `group_norm_forward` and `group_norm_backward`; on the CPU they are new
  C kernels, `Ext.group_norm_forward` and `Ext.group_norm_backward`.
- `Layers::Upsample2D` and `Tensor#upsample2d`: nearest-neighbor
  upsampling of NCHW tensors by an integer factor.
- `Optim::EMA`: an exponential moving average of parameters, with
  optional warmup of the decay, `#swap { ... }` to use the averaged
  weights for a block and `#copy_to_params`.
- Learning-rate schedules: `Optim::LambdaLR`, `Optim::StepLR` and
  `Optim::CosineAnnealingLR` (with optional linear warmup), each setting
  its optimizer's `lr`, which is now writable on every optimizer.

### Fixed

- On Linux, `Maurograd.solve` and `Tensor#logdet` died with "undefined
  symbol: LAPACKE_sgesv" where numo-linalg-alt had been built without
  LAPACKE: Debian's and Ubuntu's OpenBLAS doesn't include it. The
  installation notes and CI now install liblapacke-dev, and the
  installed-gem smoke test solves a linear system.
- Backward through a scalar Tensor broadcast against a vector, e.g.
  `vector + tensor.logdet`, failed on the CPU backend: reducing a 1-D
  array over its axis gave a Ruby Float, not an array.
- A contiguous Numo view that starts inside its parent's buffer, such as
  `x[100...200, false]`, was read from the parent's first elements: by
  every C kernel on the CPU (convolutions, pooling, batch and group
  normalization) and by the conversion of any array to MLX. The kernels
  now add the view's offset.

## [0.2.0] - 2026-11-28

### Added

- `Tensor#reshape` (`Ops::Reshape`), differentiable, with one dimension
  inferable as `-1`, e.g. `x.reshape(n, -1)`.
- `Layers::Module`, a base class for layers and models: it finds
  parameters and sublayers in instance variables (also inside Arrays and
  Hashes), and provides `parameters`, `named_parameters`, `children`,
  `modules`, `train`/`eval`/`training?`, `to`, `call` (so `model.call(x)`
  works like `forward`) and a short `inspect`. Shared parameters are listed once.
- Differentiable elementwise functions `Tensor#exp`, `#log`, `#sigmoid`,
  `#tanh` and `#silu`, and the activation layers `Layers::Sigmoid`,
  `Layers::Tanh` and `Layers::SiLU`.
- `Tensor#sum` and the new `Tensor#mean` take `axis:` (an axis or a list of
  them, negative counting from the end) and `keepdims:`; e.g.
  `x.mean(axis: [2, 3])` is global average pooling.
- `Tensor#/` (by a number or a tensor) and unary minus.
- `Maurograd.no_grad { ... }`: ops inside the block build no graph (for
  evaluation and sampling); `Maurograd.grad_enabled?`. Per thread,
  nestable, and separate from `model.eval`.
- `Module#state_dict` and `#load_state_dict` (strict by default; keys and
  shapes are checked before anything changes), and buffers: non-trainable
  state declared with `buffers :name`, which `to` moves and `state_dict`
  saves, as BatchNorm2D's running statistics now are.
- `Maurograd::SafeTensors.save` and `.load`, for the safetensors file
  format: weights saved by Maurograd load in Python's safetensors package,
  and the other way round, and loading a file can't run code.
- `Tensor#slice(axis, range)` (`Ops::Slice`), with any Ruby Range
  (`0...4`, `4..`, `-2..`), and `Tensor#chunk(n, axis:)` to split a tensor
  into equal parts, e.g. a VAE encoder's output into mean and log-variance.
- `Maurograd.concat(tensors, axis:)` (`Ops::Concat`), e.g. for the skip
  connections of a UNet.
- `Tensor#softplus` and `#log_sigmoid`, computed so they never overflow or
  underflow (`log(1 + e^x)` and `log(sigmoid(x))` directly give Infinity
  and -Infinity for large inputs); `Tensor#leaky_relu(negative_slope:)`;
  `Tensor#clamp(min:, max:)`; and the layers `Layers::LeakyReLU` and
  `Layers::Softplus`.
- `Tensor#detach`: the same data as a new leaf that stops gradients.
- `Tensor#logsumexp(axis:, keepdims:)` (`Ops::LogSumExp`),
  `Tensor#log_softmax(axis:)` (`Ops::LogSoftmax`) and `Tensor#softmax`,
  computed with the maximum subtracted first, so they stay finite for
  logits in the thousands.
- `Losses::BCEWithLogits` (`reduction: :mean` or `:sum`): binary
  cross-entropy on logits, finite and with a full gradient even for
  confident wrong predictions.
- `Maurograd.randn`, `.rand`, `.randn_like` and `.rand_like`: random
  tensors drawn by their backend (on the GPU for MLX), seeded by
  `Maurograd.seed!`.
- Backend methods `slice`, `pad`, `concat`, `normal`, `uniform`, `log1p`,
  `abs`, `maximum`, `minimum`, `greater` and `greater_equal`, on the CPU
  and MLX backends.

### Changed

- Every built-in layer, and `Sequential`, is now a `Layers::Module`.
  Parameter order is unchanged.
- `BatchNorm2D` no longer overrides `to`; its running statistics are
  buffers.
- `Sequential.new` raises `TypeError` for a layer that isn't a
  `Layers::Module`, instead of silently skipping its parameters.

## [0.1.0] - 2026-11-27

First public release.

### Added

- Tensors with reverse-mode automatic differentiation over arbitrary
  computation graphs (gradients from multiple paths are summed).
- Ops: addition, subtraction and multiplication with broadcasting, power,
  sum, 2D matrix product, linear, 2D convolution (stride, padding), 2D max
  pooling, ReLU, 2D batch normalization, dropout, flatten, and axis
  permutation (`Tensor#transpose`, `Tensor#permute`).
- Layers: `Conv2D`, `Linear`, `MaxPool2D`, `ReLU`, `BatchNorm2D`,
  `Dropout`, `Flatten`, `Sequential`, with `train`/`eval` modes.
- Losses: cross-entropy with logits (class indices or soft targets), MSE,
  binary cross-entropy.
- Optimizers: SGD with momentum and weight decay; Adam.
- MNIST download and loading, and shuffled mini-batching.
- `Maurograd.seed!` for reproducible runs.
- Compute backends behind one interface: `:cpu` (Numo plus C kernels, with
  Apple's Accelerate on macOS and OpenBLAS elsewhere) and `:mlx` (the Apple
  Silicon GPU through MLX, in the separate `maurograd-mlx` gem). Select
  with `MAUROGRAD_BACKEND`, `Maurograd.backend =` or `model.to`.
- Examples: LeNet on MNIST, and LeNet with and without BatchNorm.

### Defaults worth knowing

- BLAS/OpenMP thread pools default to one thread unless
  `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS` are set.
- The MLX backend computes float32 matrix products at full precision
  (`MLX_ENABLE_TF32=0`) unless the variable is set.

### Known limitations

- `MatMul` supports 2D matrices only (no batched products).
- No module base class, general reshape, `no_grad` mode or model
  saving/loading yet.
- No pure-Ruby fallback: the C extension must build.

[Unreleased]: https://github.com/mtortonesi/maurograd/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/mtortonesi/maurograd/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mtortonesi/maurograd/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mtortonesi/maurograd/releases/tag/v0.1.0
