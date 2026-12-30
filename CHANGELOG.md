# Changelog

All notable changes to Maurograd are documented here. The project follows
[Semantic Versioning](https://semver.org/); before 1.0, a minor version bump
(0.1 → 0.2) may include breaking changes.

The `maurograd`, `maurograd-mlx` and `maurograd-cuda` gems are released
together, at the same version.

## [Unreleased]

### Added

- `Datasets::CIFAR10`: downloads and loads the CIFAR-10 images.
- `examples/cifar10_resnet.rb`: a residual network on CIFAR-10, with
  options to leave out its shortcuts or batch normalization.

### Changed

- Generated CPU kernels are compiled with `-O3`, as the extension is, not
  `-O2`, at which GCC leaves many of their loops unvectorized. With GCC a
  compiled LeNet step was slower than an eager one: 1.09 of its time on an
  i7-14700K with GCC 13. Now it takes 0.99, and an MLP step 0.61 (it was
  0.65). Results are the same, bit for bit. Kernels are compiled again on
  first use.
- On the CUDA backend, compiled code no longer checks the class indices
  given to `one_hot` (the targets of `CrossEntropyWithLogits`), which made
  Ruby wait for the GPU at every step: as on MLX, an index out of range
  gives a row of zeros, and raises with `MAUROGRAD_CHECK=1`. Eager mode
  always checks.
- On the CUDA backend, a thread adds up 32 elements of a sum, not 256, so
  that sums use more of the GPU. Elements are added in another order, so
  sums can differ from 0.4.0's in the last digits; compiled and eager
  code still agree bit for bit. On an RTX 5090 compiled sums
  of up to a million elements take 0.43 to 0.78 of the time; along one
  axis of a [20000, 1000] array they take 1.2 to 1.3 times as long. With
  both changes a compiled LeNet step takes 0.62 ms, not 0.74, and an
  eager one 0.93, not 1.05.
- On the CPU, 2D convolutions copy whole pieces of the images' rows for
  the matrix product, a tile of images at a time, not one receptive field
  after the other, and use less memory: the copy is kept for the weight's
  gradient only up to 32 MB. On an i7-14700K, with one thread, a
  convolution and its gradients take 0.41 to 0.96 of the time on the ten
  shapes measured (the least gain is with 256 and 512 channels on 4x4
  images), and an eager LeNet step 9.8 ms, not 11.9. Results can differ
  from 0.4.0's in the last digits. `CPU.im2col` and `CPU.col2im` are
  unchanged.
- `Optim::Updates.adam` takes `one_minus_beta1:` and `one_minus_beta2:`
  (optional), and `adam_scalars` returns them.

### Fixed

- `Optim::Adam` lost precision on float32 parameters: it computed
  `1 - beta` in float32, which for 0.999 is wrong by 1.3e-5 of its value,
  and the second moment and every step carried the error. An MLP's losses
  on MNIST drifted from PyTorch's by up to 6% within 200 steps; now they
  agree to 6e-7. Trainings with Adam give slightly different numbers than
  in 0.4.0.
- Downloads of datasets follow redirects.

## [0.4.0] - 2026-12-28

The engine was rebuilt on an intermediate representation (`Maurograd::IR`).
Every operation on Tensors now runs one of the IR's ops through the
backend's kernel table, and backward runs the same gradient rules that
differentiate IR functions. The old `Ops` classes and the losses'
hand-written backward passes are gone. The public API of tensors, layers,
losses and optimizers is unchanged, apart from the changes listed below
(mostly stricter dtypes).

On that IR, code can now be compiled: `Maurograd.compile` traces Ruby code
on Tensors (a model's forward pass, or a whole training step with its
optimizer) into an IR function once, optimizes it, and from then on runs
it as a plan of kernel calls, without running the Ruby code, recording
autograd graphs or checking ops again, with the same results as eager
mode, bit for bit. On the CPU backend, chains of elementwise operations,
and the sums and maxima at their end, run as C kernels Maurograd generates
and compiles at runtime, each in one pass over memory. On the MLX backend,
the plan runs inside a function compiled by MLX itself, which fuses
elementwise operations into GPU kernels. Eager mode stays the default and
is unchanged.

Maurograd no longer depends on Numo. The CPU backend has its own arrays,
`Maurograd::CPU::Array`, and kernels, in the `maurograd_cpu` C extension,
which calls BLAS and LAPACK directly; `Tensor#data` and `#grad` are CPU
arrays. A new backend, `:ruby`, runs every op in plain Ruby, as the
reference the other backends are tested against. Maurograd runs on
TruffleRuby, on the CPU and Ruby backends (and on MLX).

### Added

- `Maurograd::CPU::Array`, the CPU backend's N-dimensional arrays of
  float32, float64 or int32 values, in the new `maurograd_cpu` C
  extension. Arrays are immutable views (shape, strides, offset) of shared
  storage: reshape, transpose, broadcasting and slicing don't copy. They
  have arithmetic operators that broadcast, `shape`, `dtype`, `to_a`,
  `item`, `[]` and `==`, and `to_numo` when the program has loaded Numo.
  `Maurograd::CPU.array(values, dtype)` builds one from Ruby Arrays.
- The Ruby backend, `Maurograd.backend = :ruby` (or
  `MAUROGRAD_BACKEND=ruby`): arrays and kernels in plain Ruby, with no
  native code of its own. It is the semantic reference for the other
  backends, each kernel a few readable loops, and is loaded on first use.
  float32 values compute in double precision and are rounded to float32
  when they leave the backend (`to_host`, `item`, `state_dict`), so its
  results differ from the CPU backend's in the last float32 bits. On
  CRuby it is 100 to 1000 times slower than the CPU backend: it is for
  checking, not for training.
- A CUDA backend, `Maurograd.backend = :cuda` (or
  `MAUROGRAD_BACKEND=cuda`), for NVIDIA GPUs: arrays in GPU memory, in the
  `maurograd_cuda` extension, and kernels generated as CUDA C++ and compiled
  at runtime with NVRTC, for elementwise operations, reductions, shape
  operations and random draws (the CPU backend's numbers), max
  pooling, batch and group normalization, matrix products through cuBLAS, `solve`, `inv` and `logdet`
  through cuSOLVER, and convolutions through cuDNN (optional: without it
  the extension builds with no convolutions). Models
  train on it, eager or compiled; compiled code runs chains of elementwise
  operations, and the reductions at their end, as single generated
  kernels, with eager mode's results, bit for bit (`MAUROGRAD_FUSE=0`
  turns that off), and frees each array right after its last use, without
  waiting for Ruby's garbage collector. On an RTX 5090, compiled Adam
  steps take 0.54 (an MLP) and 0.64 (LeNet) of the time they take unfused.
  The normalization kernels, forward and backward, take 0.15 to 0.26 of
  the time of the operations they replace, and a CNN's training steps with
  them 0.47 to 0.65 of the time in eager mode, 0.57 to 0.75 compiled.
  BatchNorm2D's running statistics come from the same kernel, not from a
  second pass over the batch. In eager mode the GPU memory pool runs
  the garbage collector, mostly minor collections of 0.3 ms or less, so
  that garbage doesn't fill the GPU. It ships as the
  `maurograd-cuda` gem.
- TruffleRuby support: `gem install maurograd` builds and runs on
  TruffleRuby (tested with 40.1), on the CPU, Ruby, MLX and CUDA backends.
  The Ruby backend gains most: an MLP training step takes 1.8 ms on
  TruffleRuby, 34 ms on CRuby. `bake test_truffleruby` builds the extensions
  for TruffleRuby and runs the tests that don't need Numo there (1901 of
  2310), with the CPU and Ruby backends as the default. A bug in
  TruffleRuby 40.1.1's JIT can give wrong values: the README has the option
  that avoids it, and the task uses it.
- A Philox4x32-10 random number generator, `Maurograd::CPU::Generator`
  (`Maurograd::CPU.generator`), which `Maurograd.seed!` seeds. The CPU and
  Ruby backends draw from it by the same rules, so a seed gives the same
  values on both, bit for bit.
- `Tensor#to_host`: the values as a CPU array, on any backend.
- `Maurograd::IR`, an intermediate representation of tensor programs:
  - typed SSA values, operations and functions, with an MLIR-flavored
    printer and a verifier;
  - an op registry, defined with a small language (`IR.define_op`:
    operands, normalized attributes, traits, type inference), holding 42
    core ops and 11 extension ops, each extension op with a decomposition
    into core ops;
  - `IR::Builder`, which checks every operation as it builds a function;
  - `IR::Interpreter`, the reference way to run a function, through the
    CPU or MLX backend's kernel table, falling back to decompositions;
  - `IR.decompose`;
  - `IR.vjp`, which turns a function into one that computes its
    gradients, and can be applied again for higher derivatives;
  - `IR::Compositions`, the operations with no op of their own (mean,
    sigmoid, silu, softplus, clamp, softmax, linear, the losses and
    others), written once for both eager execution and IR functions.
- `Maurograd.compile`, which compiles Ruby code on Tensors:

  ```ruby
  step = Maurograd.compile(model, optimizer) do |x, y|
    optimizer.zero_grad
    loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(x), y)
    loss.backward
    optimizer.step
    loss
  end
  loss = step.call(x, y)
  ```

  The arguments before the block are the code's state: modules,
  optimizers, `Optim::EMA`s and Tensors it may read and change.
  `Maurograd.compile(model)` compiles a module's forward pass. The result,
  a `Maurograd::Compiled`, traces the code on its first call and runs the
  trace from then on, with eager mode's results, bit for bit, on the CPU,
  Ruby and MLX backends:
  - Calls look up a cache of traces by what a trace depends on (the
    arguments' shapes and dtypes, the backend, `no_grad`, the state's
    tensors and their gradients, the modules' training flags and buffers,
    the optimizers' state), and trace again on a miss. A training step
    with Adam or momentum traces twice, before its first step makes the
    optimizer's state and after; the parameters' gradients count only for
    code that reads them before replacing them (`optimizer.zero_grad`).
    A trace that doesn't fit a closed-over tensor's type or the zero
    hyperparameters is kept next to the new one, so switching back
    doesn't trace again. Past 8 traces, a warning says to keep shapes
    fixed.
  - Optimizers carry their state from call to call: SGD's momentum,
    Adam's moment estimates and step count, EMA's averages and warmup.
    Their per-step numbers (the learning rate, Adam's bias correction)
    are computed at every call, so an LR scheduler stepped between calls
    changes the learning rate without tracing again.
  - Other Ruby values the code reads (numbers, flags, its control flow)
    are baked into the trace, as with JAX's `jit`. Numbers passed as
    arguments are inputs, not baked in. Maurograd's random ops draw again
    at every call, but random numbers drawn with Numo or Ruby's `Random`
    are drawn once, while tracing. Code that reads a traced tensor's
    values (`item`, `to_host`) raises `Maurograd::TraceError`, and so does
    an LR scheduler stepping inside compiled code.
  - Calls return Tensors that don't require grad: compiled code isn't
    differentiated through.
  - `Compiled#trace` and `#function` show the trace and the optimized IR
    function a call runs.

  Compiled code runs faster where Ruby's per-op overhead dominates, or
  elementwise operations' passes over memory, and about as fast as eager
  where convolutions and matrix products take the time. Its time as a
  fraction of eager's (`bench/ab.rb`, M5, CRuby, CPU):

  | Workload | Compiled / eager |
  |---|---|
  | A chain of 301 small ops, forward and backward | 0.013 |
  | maurograd-dgm's flow matching on 2D toy data, training step | 0.37 |
  | The same model, sampling | 0.37 |
  | MLP 784-256-256-10, batch 128, training step | 0.52 |
  | LeNet-5, batch 128, training step | 0.99 |
  | maurograd-dgm's DDPM UNet, training step | 0.96 |

  On the CPU backend, compiled code fuses: a chain of elementwise
  operations whose results have one shape (arithmetic, `exp`, `log`,
  `tanh`, `relu` and the other elementwise ops, casts, the gradients of
  activations), the broadcasts, transposes, reshapes, slices and scalar
  constants feeding it, and the sums and maxima of its values
  (`reduce_sum`, `reduce_max`, so `sum` and `mean` too) run as one C
  kernel, generated for the function, which keeps intermediate values in
  registers and writes only the values used elsewhere. Kernels are
  compiled with the C compiler Ruby was built with (`MAUROGRAD_CC`
  overrides it), loaded by the `maurograd_cpu` extension itself (no
  Fiddle, so on TruffleRuby too), and cached on disk
  (`MAUROGRAD_CACHE_DIR`, else `$XDG_CACHE_HOME/maurograd/kernels`, else
  `~/.cache/maurograd/kernels`): the first trace of a function takes a
  compile, about 0.1 s, later processes load it. The results are eager
  mode's, bit for bit: every operation computes what the eager kernel
  computes, with the same vector math (vForce on macOS) where the eager
  kernel uses it, and sums add their elements in the eager kernel's
  order (and a sine and a cosine of one value stay two calls, where
  compilers would merge them into a `sincos` that rounds differently). `MAUROGRAD_FUSE=0` turns fusion off (compiled code then runs a
  kernel per op, as before); without a C compiler, compiled code runs
  unfused and says so once. A kernel checks the layouts of its inputs at
  every call and, given other ones (a transposed view passed in), runs
  its operations one by one. Against compiled CPU steps running a kernel
  per op (as before fusion): an MLP training step takes 0.72 of the
  time, the flow-matching step 0.56 and its sampling 0.81, the chain of
  small ops 0.17; LeNet and the UNet, whose time goes to convolutions,
  are as fast (1.01, 0.99).

  On the MLX backend, compiled code is lowered to MLX: the plan runs
  inside a function compiled by MLX (`Maurograd::MLX.compile`, new), which
  runs a whole step as one graph and fuses elementwise operations into
  Metal kernels. Ruby runs the plan only when MLX traces it. The results
  are eager mode's, bit for bit, random draws included (they are drawn
  before each call, in order, and passed in), except for `pow` (`**`),
  which MLX's compiled kernels compute a few float32 ulps away from its
  precompiled ones. `one_hot` can't check its class indices inside MLX's
  compiled code: with `MAUROGRAD_CHECK=1` the call still raises for an
  index out of range, after the fact; without it, such an index gives a
  row of zeros. Its time as a fraction of eager's (`bench/ab.rb`, M5):

  | Workload (MLX) | Compiled / eager |
  |---|---|
  | A chain of 301 small ops, forward and backward | 0.26 |
  | maurograd-dgm's flow matching on 2D toy data, training step | 0.40 |
  | The same model, sampling | 0.14 |
  | MLP 784-256-256-10, batch 128, training step | 0.45 |
  | LeNet-5, batch 128, training step | 0.48 |
  | maurograd-dgm's DDPM UNet, training step | 0.70 (164 ms against 232) |
- `Maurograd.value_and_grad` and a function form of `Maurograd.grad`,
  which compile the gradients of a function of Tensors with respect to
  some of its arguments:

  ```ruby
  loss_and_grads = Maurograd.value_and_grad(argnums: [0, 1]) { |w, b, x, y| loss(w, b, x, y) }
  loss, (dw, db) = loss_and_grads.call(w, b, x, y)
  dw, db = Maurograd.grad(argnums: [0, 1]) { |w, b, x, y| loss(w, b, x, y) }.call(w, b, x, y)
  ```

  An Integer `argnums` gives one gradient, an Array an Array of them; with
  `has_aux: true` the block returns `[value, aux]`, and `aux` is passed
  through. The gradients are eager mode's, bit for bit.
- What compilation is built on:
  - `Maurograd::Trace` (`Trace.capture`) records the ops Ruby code runs
    into an IR function, by running it on a tracing backend. Autograd and
    the optimizers' updates are traced as they are.
  - `IR::Executor` runs an IR function as a plan generated once as a Ruby
    method that calls the backend's kernels directly. It frees each value
    after its last use, and hands the forward op's side data (im2col,
    argmax, normalization statistics) to its gradient, as eager mode does.
  - `IR::Passes`: `canonicalize`, `fold_constants`, `cse`, `dce` and
    `optimize`. Every rewrite is exact, so an optimized function gives the
    original's results bit for bit, and passes never touch random ops.
  - `Optim::Compilable`, included in `Optimizer` and `EMA`, splits a step
    into its Ruby part, `#step_hyperparameters` (this step's numbers; it
    advances the counters), and its array part, and declares the
    per-parameter state arrays (`state_arrays :m, :v`), so compiled code
    can carry them.
- `Maurograd::Eager`, the op emitter that runs the IR's ops on Tensors.
  Each call is checked as `IR::Builder` checks it, with the checks memoized
  per call signature, and the emitter records the autograd graph.
- `Maurograd.grad(outputs, inputs, grad_outputs:, create_graph:,
  allow_unused:)` returns the gradients of outputs with respect to inputs as
  Tensors, and leaves every `.grad` alone. With `create_graph: true`, the
  gradients can be differentiated again, for gradient penalties or
  Hessian-vector products:
  - `inputs` may be intermediate tensors;
  - `grad_outputs` may be Tensors, which are differentiated through too;
  - an input the outputs don't depend on raises, unless
    `allow_unused: true`, which gives `nil` for it.

  Every op has second derivatives except max pooling: those raise
  `NotImplementedError`.
- `Maurograd.initial_seed`: the seed `Maurograd.seed!` was last given. A
  backend loaded after seeding (MLX) starts from it, so its draws are
  reproducible too.
- `Maurograd.enable_grad { ... }` records the graph again inside
  `Maurograd.no_grad`, as `torch.enable_grad` does.
- Backend methods `sin` and `cos` (x in radians), on every backend and in
  compiled code, as IR ops (`sin`, `cos`) with their gradients: on the
  CPU through libm (`sinf`, `cosf`), in every layout. maurograd-dgm
  computes its time embeddings with them, on the backend.
- Dtype methods on `Tensor`: `dtype` (`:f32`, `:f64` or `:i32`), `type`
  (its `IR::Type`) and `cast(dtype)`, which converts and is differentiable.
  `Tensor#coerce` makes `2.0 - x` and `0.5 * x` work.
- `Tensor#conv2d(weight, bias = nil, stride:, padding:)`: a bias and
  keyword arguments.
- `Optim::Updates`, the optimizers' update rules as pure functions (`sgd`,
  `adam`, `adam_scalars`, `ema`). Each takes a parameter, its gradient and
  its state, and returns the new ones. `SGD`, `Adam` and `EMA` run on
  them, and given an `IR::Builder` they build the update into an IR
  function.
- `ConvTranspose2D`'s `output_padding` can differ along H and W
  (`[oh, ow]`).
- YARD tags (`@param`, `@return`, `@raise`) on every public method in `lib/`,
  with the types and shapes of arguments and results; the prose that listed
  arguments became tags. The MLX backend's methods refer to the CPU
  backend's, which documents the backend interface. `.yardopts`, and YARD
  as a development dependency.
- RBS signatures of the public API, in `sig/maurograd.rbs` and
  `sig/maurograd_ir.rbs` (shipped in maurograd) and `sig/maurograd_mlx.rbs`
  (in maurograd-mlx). They declare the contracts the pieces share as
  interfaces: `Backends::_NativeArray` (what every backend's arrays
  support) and `Backends::_Backend` (the backend interface, which
  `Backends::CPU` and `Backends::MLX` extend). Numo publishes no
  signatures, so the Numo classes they name are declared, without methods.
- `bake documentation` (every public object documented, no YARD warnings),
  `bake signatures` (`rbs validate`, and a signature for every public
  method) and `bake signatures_test` (the test suite with every call
  checked against its signature, through `rbs/test`). CI runs the first
  two on every push, and the third weekly (the Signatures workflow, which
  can also be started by hand); RBS is a development dependency.
- Benchmarks: `bench/bench_baseline.rb` times per-op overhead and whole
  training steps on every available backend. `bench/ab.rb` compares two
  versions (two commits, or a commit and the working tree) in alternating
  fresh processes, and gives the ratio with a 95% confidence interval.
  Both run the workloads compiled too (`COMPILE=1`, `--compile`), and
  `ab.rb` compares compiled and eager steps of one version.

### Changed

- The CPU extension is compiled without contracting multiplications and
  additions into fused multiply-adds (`-ffp-contract=off`), as generated
  kernels are, so that results don't depend on the compiler: on the CPU,
  `tanh`'s gradient, batch and group normalization and normal random
  draws change in their last bits.
- Breaking: `Tensor#data` and `#grad` on the CPU backend are
  `Maurograd::CPU::Array`s, not Numo arrays. Code that called Numo methods
  on them can convert with `to_numo` (after `require "numo/narray"`) or
  use Tensor operations. `Tensor.new` still takes Numo arrays when Numo is
  loaded.
- Breaking: `Module#state_dict`, `SafeTensors.load` and the MNIST dataset
  return CPU arrays (the MNIST labels as int32), and `Utils.im2col`,
  `Utils.col2im` and `Datasets::Batching.batches` take them.
  `SafeTensors.save` stores F32, F64 and I32 tensors; `load` reads the
  other integer dtypes as I32.
- Breaking: random numbers come from the Philox generator, so the same
  seed gives different values than before, and `Maurograd.seed!` no
  longer seeds Numo's generator.
- Breaking: the MLX backend draws random numbers with a key of its own
  (`Backends::MLX.random_key`), which `Maurograd.seed!` sets and every
  draw splits, instead of MLX's global key, so a seed gives other numbers
  on MLX than in 0.3.0. An explicit key is what lets compiled code on MLX
  draw new numbers at every call.
- Breaking: `Maurograd::Ext` and its extension, `maurograd_ext`, are gone;
  the CPU backend's kernels are the functions of `Maurograd::CPU`.
- `Tensor#data=` and `#grad=` take host data (CPU arrays, Ruby Arrays or
  Numo arrays) and convert it to the tensor's backend.
- On the CPU, float64 convolutions, transposed convolutions, max pooling
  and normalizations have kernels of their own (in 0.3.0 they computed in
  float32 and returned float32).
- The convolution kernels propagate NaN and infinite values; in 0.3.0
  the backward pass of `conv2d` and the forward pass of `conv_transpose2d`
  raised on them.
- The MLX backend converts to and from host data without Numo.
- Breaking: dtypes are strict. An operation on tensors of different dtypes
  raises `ArgumentError` (`add: operand dtypes differ: f32[2,3], f64[2,3]`)
  instead of promoting to the wider one. `Tensor#cast` converts
  explicitly. Ruby numbers and Arrays take the tensor's dtype, and native
  arrays keep theirs. In particular:
  - loss targets must have the prediction's dtype (cross-entropy's class
    indices may be any integer or float array);
  - `BatchNorm2D` and `GroupNorm` with float64 inputs and float32
    parameters raise;
  - an optimizer given a gradient of another dtype than its parameter
    raises.
- Breaking: the `Ops` module is gone (`Ops::Add` through `Ops::Conv2D`,
  `Ops::MaxPool2D`, `Ops::BatchNorm2D`, `Ops::GroupNorm`, `Ops::Dropout`
  and the rest), and so are `Utils.unbroadcast`, `Utils.pad_nchw` and
  `Utils.t2d`.
- Breaking: the backends lost the methods only the old ops called:
  - `conv2d_forward`/`conv2d_backward` and
    `conv_transpose2d_forward`/`conv_transpose2d_backward`;
  - `maxpool2d_forward`/`maxpool2d_backward` and
    `relu_forward`/`relu_backward`;
  - `batchnorm2d_forward`/`batchnorm2d_backward` and
    `group_norm_forward`/`group_norm_backward`.

  They gained `ir_kernels` (one method per IR op) and `ir_dtype`.
- Breaking: losses have no instances. `Losses::MSE.apply(pred, target)`
  and the other losses' `apply` return a Tensor as before, but `.new`,
  `#forward` and `#inputs` are gone. Their shape errors are
  `ArgumentError` (they were `RuntimeError`).
- Breaking: `Backends::CPU.name` and `Backends::MLX.name` are now
  `backend_name` (`Tensor#device` is unchanged). They overrode Ruby's
  `Module#name`, so `Backends::CPU.name` returned `:cpu` instead of
  `"Maurograd::Backends::CPU"`, which broke tools that rely on it, such as
  RBS's runtime checker.
- `Optim::Adam` computes its update as PyTorch does, with the bias
  corrections folded into the step size and epsilon. Results differ from
  before in the last float32 bits. The moment estimates have the
  parameter's dtype, and are `nil` until the first step.
- `x / y` is a real division (it was `x * y**-1`), and differs from
  before in the last bits.
- `sum(axis: [])` and `mean(axis: [])` are the identity (they reduced
  over every axis).
- `Tensor#backward(gradient)` converts the gradient to the tensor's dtype,
  and checks its shape.
- Error messages for mismatched shapes and attributes are the IR's: they
  name the op and the operand types (`matmul: expects [m, k] and [k, n]
  matrices, got f32[2,3] and f32[4,5]`).
- Dropout draws its masks from the backend's `random_bernoulli` kernel,
  so a seeded run's masks differ from before.
- The CPU backend's reductions, `maximum`, `minimum` and `logdet` keep
  float64 inputs float64 (they returned float32).
- Speed, measured with `bench/ab.rb` against the engine before the
  rewrite (an M5 MacBook Pro, time per step, lower is better):

  | Workload | CPU | MLX |
  |---|---|---|
  | MLP training step | 0.36 | 1.20 |
  | LeNet training step | 0.73 | 1.12 |
  | Flow matching on 2D toy data, training step | 0.56 | 1.04 |
  | The same model, sampling | 0.37 | 0.97 |
  | DDPM UNet training step | 0.63 | 0.99 |

  On the CPU, the new array type costs less per operation than Numo's,
  new C kernels compute tanh and the logistic function (sigmoid, SiLU)
  and their gradients, and the convolutions got faster. On MLX, small
  models are slower: each op costs more Ruby to dispatch, and the
  optimizers run several ops per parameter. Models need about 25 steps to
  reach full speed, where 6 sufficed before.

- `Layers::BatchNorm2D` takes its running statistics, on the CPU, MLX and
  CUDA backends, from what the normalization kernel computed (the new IR op
  `batchnorm2d_statistics`), not from two more passes over the batch: the
  layer's forward and backward take about 0.6 of the time on the CPU, and
  0.8 on MLX in eager mode (compiled, MLX already computed them once).
- On MLX, batch normalization computes its batch variance as a product
  rather than a power, which changes its results in the last bits.
- Optimizers split `step` in two: `#step_hyperparameters`, which gives
  this step's numbers and advances counters such as Adam's step count, and
  the private `apply_step`, which updates the parameters. A custom
  optimizer may still override `step` itself; compiled, its numbers are
  then baked into the trace.
- Tested on Ruby 4.1 too: CI runs the suite on 3.3, 3.4, 4.0 and 4.1, and
  everything else (lint, macOS and MLX, packaging, signatures) on 4.1. The
  development dependencies move to numo-narray-alt 0.12 and
  numo-linalg-alt 0.11, as numo-narray-alt 0.9 doesn't build on Ruby 4.1.

### Removed

- numo-narray-alt and numo-linalg-alt are no longer dependencies of the
  `maurograd` gem (only development dependencies, for the tests). On
  Linux, installing Maurograd needs OpenBLAS but no longer LAPACKE.

### Fixed

- `CrossEntropyWithLogits` with probability targets whose rows don't sum
  to 1 now has the right gradient, `(softmax * sum(target) - target) / N`.
- `2.0 - x` and other arithmetic with a Ruby number first raised; they now
  work.
- The `Optim::EMA` example saved the averaged model with a `model.save`
  method that doesn't exist; it now uses `SafeTensors.save(model.state_dict, ...)`.
- Profiling with StackProf on macOS could hang the CPU backend's matrix
  products: StackProf's handler, interrupting one on Accelerate, died, and
  Ruby's crash report hung. The CPU backend's BLAS and LAPACK calls now
  run with the profilers' timer signals (SIGPROF, SIGALRM) blocked, and
  handle them when they return.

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

[Unreleased]: https://github.com/mtortonesi/maurograd/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/mtortonesi/maurograd/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mtortonesi/maurograd/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mtortonesi/maurograd/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mtortonesi/maurograd/releases/tag/v0.1.0
