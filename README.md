# Maurograd

Maurograd is my take on creating a framework for Artificial Neural Networks
(ANNs) in the Ruby programming language.

It started as an exercise to develop a clone of Andrej Karpathy's
[micrograd](https://github.com/karpathy/micrograd) but it almost immediately
became something more ambitious. I wanted to add support for Convolutional
Neural Networks (CNNs) and to have a reasonably CPU-competent framework. So,
after many experiments (and the corresponding performance evaluations) I ended
up with a relatively clean mostly-Ruby codebase: tensors, automatic
differentiation, layers and optimizers are Ruby, and the number crunching
runs in a small C extension with its own N-dimensional arrays, which
implements 2D convolution using the im2col + GEMM + col2im approach. For
simplicity, GEMM is performed with
[OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) (or Apple's Accelerate
framework on macOS). (In general, I hate the
idea of developing C extensions for Ruby, but they are perfect for this task.)
Earlier versions stored tensors in
[numo-narray-alt](https://github.com/yoshoku/numo-narray-alt) arrays;
Maurograd no longer needs it. Every operation can also run in plain Ruby,
on the `:ruby` backend, and Maurograd runs on
[TruffleRuby](https://github.com/oracle/truffleruby) as well as on CRuby.

The original scalar-valued micrograd clone this project started as now lives
on its own, unchanged, in
[maurograd_scalar](https://github.com/mtortonesi/maurograd_scalar) — worth a
look if you want to see backpropagation with nothing but plain Ruby arithmetic
in the way.


## Installation

```sh
gem install maurograd
```

Maurograd needs Ruby 3.3 or later. It has no gem dependencies, but it
compiles a C extension on install, so it needs a C compiler and BLAS and
LAPACK:

- **macOS**: the Xcode command line tools (`xcode-select --install`). The
  extension uses Apple's Accelerate framework, so nothing else is needed.
- **Linux**: a compiler and OpenBLAS (which includes LAPACK), e.g. on
  Debian/Ubuntu `sudo apt-get install build-essential libopenblas-dev`.

The extension is required: if it can't be built, Maurograd can't be loaded
(the `:ruby` backend still uses its arrays to exchange data with your
program).

On [TruffleRuby](https://github.com/oracle/truffleruby), `gem install
maurograd` works the same way: the extension builds there unchanged. But
the JIT of TruffleRuby 40.1.1 has
[a bug](https://github.com/truffleruby/truffleruby/issues/4649) that now and
then gives wrong values or crashes, in any Ruby program. It has been seen
on its JVM build, not on the native one. Until it is fixed, turn off the
optimization at fault:

```sh
export TRUFFLERUBYOPT="--experimental-options --engine.ArgumentTypeSpeculation=false"
```

For the Apple Silicon GPU backend, install mlx-c first, then the separate
`maurograd-mlx` gem:

```sh
brew install mlx-c
gem install maurograd-mlx
```

For the NVIDIA GPU backend, install the CUDA toolkit first (set `CUDA_HOME`
if it isn't in `/usr/local/cuda`) and, for convolutions, cuDNN (set
`CUDNN_HOME` if it isn't in a system directory), then the separate
`maurograd-cuda` gem:

```sh
gem install maurograd-cuda
```

Without cuDNN the gem installs all the same, but with no convolutions. To
add them later, install cuDNN, then the gem again
(`gem install maurograd-cuda --force`).

To work on Maurograd itself: `bundle install`, then `./bin/build_ext` to
build the extensions (the MLX one is skipped without mlx-c, the CUDA one
without the CUDA toolkit) and
`bundle exec bake ci` to build and run the tests. The tests check results
against [Numo](https://github.com/yoshoku/numo-narray-alt), a development
dependency (on Linux, numo-linalg-alt needs LAPACKE too: add
`liblapacke-dev`). `MAUROGRAD_BACKEND=ruby bundle exec sus` runs them with
the Ruby backend as the default.

Numo doesn't build on TruffleRuby, so there the tests that need it are
skipped. With TruffleRuby installed and sus installed into it
(`gem install sus`, with TruffleRuby's `gem`),
`bundle exec bake test_truffleruby ruby=/path/to/truffleruby/bin/ruby`
(or `TRUFFLERUBY=...`) builds the extensions for TruffleRuby, under
`tmp/truffleruby/`, and runs the other tests there, with the CPU and the
Ruby backend as the default.

The API is documented with YARD (`bundle exec yard doc`, then open
`doc/index.html`), and typed by the RBS signatures in `sig/`, which ship
with the gems. `bundle exec bake documentation signatures` checks that
every public method has both; `bundle exec bake signatures_test` runs the
tests with every call checked against its signature (many times
slower: CI runs it weekly).


## Examples

While a full documentation will come down the road, Maurograd comes with a
few examples under `examples/` that should explain how to use the
framework:

- [`mnist.rb`](examples/mnist.rb): a multi-class classifier for digit
  recognition on the MNIST dataset, based on the LeNet CNN architecture
  (`--compile` runs it compiled; see below).
- [`mnist_batchnorm.rb`](examples/mnist_batchnorm.rb): the same LeNet-style
  CNN, trained twice - once as-is, once with a `BatchNorm2D` layer after
  every `Conv2D` - so you can see what BatchNorm actually changes about
  training, rather than just reading about it.
- [`cifar10_resnet.rb`](examples/cifar10_resnet.rb): a residual network on
  the color images of CIFAR-10, best on a GPU. Its shortcuts and its batch
  normalization can be left out, to see what each is for.

Models with more than a chain of layers subclass `Layers::Module`: keep
layers and parameters in instance variables and write `forward`, and
`parameters`, `train`/`eval` and `to` work with no further code. A
residual block, for instance:

```ruby
class ResidualBlock < Maurograd::Layers::Module
  def initialize(channels)
    @conv1 = Maurograd::Layers::Conv2D.new(channels, channels, 3, padding: 1)
    @conv2 = Maurograd::Layers::Conv2D.new(channels, channels, 3, padding: 1)
  end

  def forward(x)
    x + @conv2.call(@conv1.call(x).relu)
  end
end
```

To save a trained model and load it back later, use its `state_dict`,
written in the [safetensors](https://github.com/huggingface/safetensors)
format (readable from Python too):

```ruby
Maurograd::SafeTensors.save(model.state_dict, "model.safetensors")
model.load_state_dict(Maurograd::SafeTensors.load("model.safetensors"))
```

Wrap evaluation and sampling in `Maurograd.no_grad { ... }`, so that no
graph is recorded, and call `model.eval` first, so that Dropout and
BatchNorm behave as at inference time.

Besides arithmetic and the layers, tensors have differentiable elementwise
functions (`exp`, `log`, `sigmoid`, `tanh`, `silu`, `softplus`,
`log_sigmoid`, `leaky_relu`, `clamp`), reductions (`sum` and `mean` over
any axes, `logsumexp`, `log_softmax`, `softmax`), and ways to cut and join
them (`slice`, `chunk`, `Maurograd.concat`), and linear algebra
(`Maurograd.solve`, `logdet`). `Maurograd.randn` and
`Maurograd.rand` draw random tensors on their backend, and `detach` cuts a
tensor off the graph. For instance, a VAE's reparameterization trick:

```ruby
mean, log_var = encoder.call(x).chunk(2, axis: 1)
z = mean + (log_var * 0.5).exp * Maurograd.randn_like(mean)
```

Tensors have a dtype (`:f32`, `:f64` or `:i32`; `tensor.dtype`), and
operations never convert it on their own: an operation on an f32 and an f64
tensor raises, and `tensor.cast(:f64)` converts explicitly. Ruby numbers and
Arrays take the tensor's dtype, so `x * 2.0` and `2.0 - x` stay f32.

`loss.backward` adds gradients to each parameter's `.grad`.
`Maurograd.grad` instead returns them as Tensors, and with
`create_graph: true` they can be differentiated again, as a gradient
penalty or a Hessian-vector product needs:

```ruby
x = Maurograd::Tensor.new([1.0, 2.0, 3.0], requires_grad: true)
y = (x**3).sum
dx = Maurograd.grad(y, x, create_graph: true) # 3x^2, as a Tensor
Maurograd.grad(dx.sum, x)                     # 6x
```

(An MLP classifier for the two moons dataset also exists, but it's built on
the scalar-valued engine, so it now lives in
[maurograd_scalar](https://github.com/mtortonesi/maurograd_scalar) instead.)


## Compiling

Code on tensors can be compiled with `Maurograd.compile`, from a model's
forward pass to a whole training step. The arguments before the block are
the state the code reads and changes:

```ruby
step = Maurograd.compile(model, optimizer) do |x, y|
  optimizer.zero_grad
  loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(x), y)
  loss.backward
  optimizer.step
  loss
end

loss = step.call(x, y)             # traces the code, then runs it
predict = Maurograd.compile(model) # a model's forward pass
```

The first call traces the code: it runs it once to record the operations
it performs, backward pass and optimizer update included, as an IR
function, which it then optimizes. Later calls run that function directly,
without running the Ruby code again, recording a graph or checking each
operation. The results are eager mode's, bit for bit. The optimizers'
state (momentum, Adam's moments and step count, EMA's averages) carries
over from call to call, and an LR scheduler stepped between calls changes
the learning rate.

A call traces again when something the trace depends on changes: the
arguments' shapes or dtypes, the backend, `no_grad`, the model's
`train`/`eval` mode, or the optimizers' state (momentum, Adam's moments,
which their first step makes: so a training step with Adam traces twice).
Whether the parameters have gradients counts only for code that reads
them before `optimizer.zero_grad` replaces them. Other Ruby values the code reads (numbers,
flags, `if`s) are fixed when it is traced, as with JAX's `jit`. Pass
values that change as arguments: a number passed as an argument is an
input, not fixed. That includes random numbers: those drawn by Maurograd
(`Maurograd.randn`, `rand`, `Dropout`) are drawn again at every call, but
those drawn with Numo or Ruby's `Random` are drawn once, when the code is
traced, and fixed. Code that reads tensor values while it is traced
(`item`, `to_host`) raises `Maurograd::TraceError`: keep that outside.

Compiling pays off where the time goes to Ruby rather than to the kernels
(small tensors, many operations), or to elementwise operations. On the
CPU, compiled code runs each chain of elementwise operations, with the
sums and maxima at its end, as one C kernel that Maurograd generates,
compiles with the C compiler Ruby was built with (`MAUROGRAD_CC` to pick
another) and caches on disk (`MAUROGRAD_CACHE_DIR`, by default under
`~/.cache/maurograd`), so that it passes over memory once instead of once
per operation. On an M5's CPU, a flow-matching training step on 2D data
takes 0.37 of eager mode's time, sampling from it 0.37 and an MLP
training step 0.52, while a LeNet step, whose time goes to its
convolutions, takes 0.99. The results are still eager mode's, bit for
bit. `MAUROGRAD_FUSE=0` turns the generated kernels off; without a C
compiler, compiled code runs without them and says so once.

On the MLX backend, MLX compiles the whole function itself, fusing
elementwise operations into GPU kernels. There a
LeNet step takes 0.48 of eager mode's time, sampling the flow-matching
model 0.14, and a DDPM UNet training step 0.70. Results are eager mode's,
bit for bit, except where `**` is involved, which MLX's compiled kernels
compute a few ulps differently.

On the CUDA backend, compiled code runs chains of elementwise operations,
and the reductions at their end, as single GPU kernels that Maurograd
generates, and frees each array right after its last use. On an RTX 5090,
these kernels cut a compiled training step with Adam to 0.54 (an MLP) and
0.64 (LeNet) of the time it takes compiled without them
(`MAUROGRAD_FUSE=0`). Results are eager mode's, bit for bit.

`Maurograd.value_and_grad` compiles a function's value and its gradients
with respect to some of its arguments (`Maurograd.grad` with a block gives
the gradients only):

```ruby
loss_and_grads = Maurograd.value_and_grad(argnums: [0, 1]) do |w, b, x, y|
  ((x.matmul(w) + b - y)**2).mean
end
loss, (dw, db) = loss_and_grads.call(w, b, x, y)
```


## Backends

Every operation on tensors is one of the ops of Maurograd's intermediate
representation (`Maurograd::IR`): the same ops, gradient rules and
compositions serve eager execution and IR functions, which
`IR::Interpreter` runs and `IR.vjp` differentiates. The engine is the same
everywhere, but tensor storage and the math run on a pluggable *backend*
(`lib/maurograd/backends/`), through a table of kernels, one per op:

- `:cpu` (default): `Maurograd::CPU::Array`s and the kernels of the C
  extension in `ext/maurograd_cpu`. The extension links Accelerate on
  macOS and OpenBLAS elsewhere; set `MAUROGRAD_BLAS=openblas` (or
  `accelerate`) when building to choose.
- `:ruby`: every kernel in plain Ruby (`lib/maurograd/backends/ruby.rb`),
  the reference the other backends are tested against, and the place to
  read what an op computes. It gives the CPU backend's results, except in
  the last float32 bits (it computes float32 in double precision), and
  the same random numbers for the same seed. It is far too slow on CRuby for real
  training (an MLP step takes 34 ms, against 0.2 ms on `:cpu`), but on
  TruffleRuby, which compiles it, the same step takes 1.8 ms.
- `:mlx`: [MLX](https://github.com/ml-explore/mlx) arrays, running on the
  Apple Silicon GPU, through bindings for
  [mlx-c](https://github.com/ml-explore/mlx-c) in `ext/maurograd_mlx`. It
  ships as the separate `maurograd-mlx` gem (see Installation); once that
  is installed, Maurograd loads it by itself when you ask for `:mlx`.
- `:cuda`: arrays on an NVIDIA GPU, with kernels Maurograd generates and
  compiles at runtime. It ships as the separate `maurograd-cuda` gem (see
  Installation); in a repo checkout, `bin/build_ext` builds it where the CUDA
  toolkit is installed (`CUDA_HOME`, or `/usr/local/cuda`). Every layer trains
  on it; convolutions need cuDNN, a separate download (set `CUDNN_HOME` if it
  isn't in a system directory). Compiled code (`Maurograd.compile`) fuses
  chains of elementwise operations, and the reductions at their end, into
  single GPU kernels.

Pick one for a whole script with `MAUROGRAD_BACKEND=mlx`, or in code with
`Maurograd.backend = :mlx` (before building the model) or `model.to(:mlx)`.
`tensor.item` and `tensor.to_host` read values back on any backend:
`to_host` gives a `Maurograd::CPU::Array`, which has `to_a`, and
`to_numo` too, if your program loads Numo (`require "numo/narray"`).
`tensor.data` and `tensor.grad` are the backend's own arrays.

Two runtime defaults worth knowing about:

- BLAS/OpenMP thread pools default to a single thread
  (`OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`, unless you set them):
  OpenBLAS keeps busy-waiting threads that slow training down at the
  matrix sizes Maurograd works with, badly so when a program also loads
  Numo, whose numo-linalg-alt brings a second OpenBLAS pool.
- The MLX backend runs float32 matrix products at full precision
  (`MLX_ENABLE_TF32=0`, unless you set it), like the CPU backend.



## Disclaimers

At its heart, Maurograd is a didactic project. It is designed to be as simple
as possible, while reasonably CPU-competent. The project's goal is to enable
students to easily understand the inner working of serious ANN frameworks, by
leveraging Ruby's expressiveness and readability. So, Maurograd is not a
state-of-the-art ANN solution from the performance point of view - and never
will be. If you have a performance-oriented focus, you will be much better
served by [torch.rb](https://github.com/ankane/torch.rb) or (if you are on
Apple silicon) [mlx-ruby](https://github.com/skryl/mlx-ruby).

In addition, while developing Maurograd I heavily used AI-assisted coding
solutions. A secondary goal of this project for me was to familiarize with
state-of-the-art AI coding tools. I am completely open and unapologetic about
this. Of course, I ended up revising most of the code generated by AI. I would
guess that at the time of this writing (2026) the majority of software projects
are being developed with a similar approach.


## License

This software is available as open source under the terms of the [MIT
License](https://opensource.org/licenses/MIT).
