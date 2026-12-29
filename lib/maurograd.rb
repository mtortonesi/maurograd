# Maurograd (tensor autograd) - default entrypoint.
#
# This file intentionally requires an explicit, minimal set of files
# (rather than a directory-wide Dir[...] require) to keep the public API
# predictable.
#
# The original micrograd-style scalar engine this project started as now
# lives in its own repo: https://github.com/mtortonesi/maurograd_scalar

require_relative "maurograd/bootstrap"

Maurograd::Bootstrap.limit_blas_threads!

# Tensors with reverse-mode automatic differentiation, neural network layers,
# losses and optimizers, on pluggable backends (Backends), built on an
# intermediate representation of tensor programs (IR).
module Maurograd
  # Version first (so clients can check Maurograd::VERSION early).
  require_relative "maurograd/version"

  # Maurograd.debug flag, off by default (used by Utils.assert_finite!).
  require_relative "maurograd/debug"

  # Maurograd.no_grad { ... }: switches gradient recording off.
  require_relative "maurograd/grad_mode"

  # Maurograd.seed! for reproducible runs.
  require_relative "maurograd/seed"

  # Compute backends (where tensor data lives): the CPU one is always
  # loaded; optional ones (MLX) load on first use.
  require_relative "maurograd/backends"
  # The CPU backend's arrays and kernels (the maurograd_cpu extension).
  require_relative "maurograd/cpu_array"
  require_relative "maurograd/backends/cpu"
  require_relative "maurograd/backends/cpu_kernels"
  require_relative "maurograd/codegen/c_compiler"
  require_relative "maurograd/codegen/kernel"
  require_relative "maurograd/codegen/expressions"
  require_relative "maurograd/codegen/c_emitter"
  require_relative "maurograd/codegen/runner"

  # Core tensor type (autograd graph node).
  require_relative "maurograd/tensor"

  # Maurograd.randn / .rand: random tensors drawn on their backend.
  require_relative "maurograd/random"

  # Utilities used by multiple ops (broadcast reduction, im2col/col2im, etc.).
  require_relative "maurograd/utils/utils"

  # Layers (high-level modules that own parameters).
  require_relative "maurograd/layers/module"
  require_relative "maurograd/layers/conv2d"
  require_relative "maurograd/layers/conv_transpose2d"
  require_relative "maurograd/layers/linear"
  require_relative "maurograd/layers/flatten"
  require_relative "maurograd/layers/reshape"
  require_relative "maurograd/layers/maxpool2d"
  require_relative "maurograd/layers/relu"
  require_relative "maurograd/layers/activations"
  require_relative "maurograd/layers/batchnorm2d"
  require_relative "maurograd/layers/group_norm"
  require_relative "maurograd/layers/upsample2d"
  require_relative "maurograd/layers/dropout"
  require_relative "maurograd/layers/sequential"

  # Loss functions
  require_relative "maurograd/losses/bce"
  require_relative "maurograd/losses/bce_with_logits"
  require_relative "maurograd/losses/mse"
  require_relative "maurograd/losses/cross_entropy_with_logits"

  # Optimizers
  require_relative "maurograd/optim/updates"
  require_relative "maurograd/optim/optimizer"
  require_relative "maurograd/optim/sgd"
  require_relative "maurograd/optim/adam"
  require_relative "maurograd/optim/ema"
  require_relative "maurograd/optim/lr_scheduler"

  # The intermediate representation, the eager emitter that runs its ops,
  # and tracing, which records them into IR functions.
  require_relative "maurograd/ir"
  require_relative "maurograd/eager"
  require_relative "maurograd/trace"
  require_relative "maurograd/codegen/partitioner"
  require_relative "maurograd/codegen/fused_executor"
  # Maurograd.compile: traced, optimized code, run as a plan.
  require_relative "maurograd/compiled"
  # Maurograd.value_and_grad, and Maurograd.grad of functions.
  require_relative "maurograd/value_and_grad"

  # Saving and loading weights (safetensors format).
  require_relative "maurograd/safetensors"

  # Datasets
  require_relative "maurograd/datasets/mnist"
  require_relative "maurograd/datasets/cifar10"
  require_relative "maurograd/datasets/batching"
end
