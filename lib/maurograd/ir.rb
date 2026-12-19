module Maurograd
  # Maurograd's intermediate representation: programs over tensors as
  # functions of SSA values, the form that later phases trace, transform
  # (gradients, optimizations) and lower to backends.
  #
  # A function has typed parameters, a body of operations in execution
  # order, and the values it returns:
  #
  #   func @forward(%0: f32[32,128], %1: f32[128,64]) -> f32[32,64] {
  #     %2 = matmul %0, %1 : f32[32,64]
  #     return %2
  #   }
  #
  # Every value is defined exactly once, by a parameter or by one result of
  # an operation, before it is used. Types are concrete: a dtype and a shape
  # of Integers. Every object is immutable.
  #
  # The eager engine (Eager::Emitter) runs the same ops on Tensors, and
  # backward runs the same gradient rules IR.vjp uses.
  module IR
    # Base class of the IR's errors.
    class Error < StandardError; end

    # Raised by Verifier.verify! for a malformed function; the message lists
    # every problem found.
    class VerificationError < Error; end
  end
end

require_relative "ir/types"
require_relative "ir/function"
require_relative "ir/printer"
require_relative "ir/op_def"
require_relative "ir/registry"
require_relative "ir/verifier"
require_relative "ir/builder"
require_relative "ir/interpreter"
require_relative "ir/executor"
require_relative "ir/passes"
require_relative "ir/decompose"
require_relative "ir/autodiff"
require_relative "ir/ops/elementwise"
require_relative "ir/ops/reductions"
require_relative "ir/ops/shape"
require_relative "ir/ops/linalg"
require_relative "ir/ops/nn"
require_relative "ir/ops/creation"
require_relative "ir/ops/random"
require_relative "ir/ops/extension"
require_relative "ir/compositions"
