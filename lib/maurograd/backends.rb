require_relative "grad_mode"

module Maurograd
  # Compute backends: where tensor data lives and which code runs the math.
  #
  # Maurograd's autograd (Tensor, Ops, the backward graph walk) is the same
  # for every backend. What a backend provides is the array type stored in
  # Tensor#data / Tensor#grad (its "native" arrays) and the operations the
  # Ops need on them. Backends::CPU is the reference implementation (Numo +
  # the C extension); see it for the full interface, documented method by
  # method.
  #
  # The contract has two parts:
  #
  # 1. Native arrays support Ruby arithmetic directly: + - * / ** and unary
  #    minus, between two arrays (with NumPy-style broadcasting) and between
  #    an array and a Numeric on either side. Op formulas use these
  #    operators as-is, so they read like the math.
  #
  # 2. Everything else (creation, reductions, reshaping, math functions,
  #    the fused NN kernels, conversion to/from host memory) is a method on
  #    the backend object: `tensor.backend.sum(x, axis: 1)`.
  #
  # Usage:
  #
  #   Maurograd.backend = :mlx          # default for tensors created from now on
  #   model.to(:mlx)                    # move an existing model's parameters
  #   t = Maurograd::Tensor.new(data, backend: :cpu)
  #
  # In the documentation, "native array" is the type of a backend's arrays:
  # Numo::NArray on CPU, Maurograd::MLX::Array on MLX.
  module Backends
    @registry = {}
    @loaders = {}

    class << self
      # Registers a backend object under `name`.
      #
      # @param name [Symbol, String]
      # @param backend [Module] an implementation of the interface of Backends::CPU
      # @return [Module] the backend
      def register(name, backend)
        @registry[name.to_sym] = backend
      end

      # Registers a lazy loader for an optional backend: `block` runs the
      # first time the backend is requested, and must register it.
      #
      # @param name [Symbol, String]
      # @yieldreturn [void]
      # @return [Proc] the loader
      def register_loader(name, &block)
        @loaders[name.to_sym] = block
      end

      # Looks a backend up by name (Symbol/String), or returns it unchanged
      # if it already is a backend object.
      #
      # @param name_or_backend [Symbol, String, Module]
      # @return [Module] the backend, loaded on first use
      # @raise [ArgumentError] for an unknown backend
      # @raise [LoadError] if an optional backend can't be loaded (e.g. maurograd-mlx isn't installed)
      def fetch(name_or_backend)
        return name_or_backend unless name_or_backend.is_a?(Symbol) || name_or_backend.is_a?(String)

        name = name_or_backend.to_sym
        unless @registry.key?(name)
          loader = @loaders[name]
          raise ArgumentError, "unknown backend #{name.inspect} (available: #{available.inspect})" unless loader

          loader.call
          raise LoadError, "loading backend #{name.inspect} did not register it" unless @registry.key?(name)
        end
        @registry[name]
      end

      # Backend objects loaded so far.
      #
      # @return [Array<Module>]
      def loaded
        @registry.values
      end

      # Names of the backends that are registered or can be loaded.
      #
      # @return [Array<Symbol>]
      def available
        (@registry.keys + @loaders.keys).uniq
      end
    end
  end

  # The MLX backend ships separately, in the maurograd-mlx gem (it needs
  # mlx-c and its own extension), so it is only loaded the first time
  # someone asks for it. A plain `require` (not require_relative) finds it in
  # whichever installed gem provides it, or under lib/ in a repo checkout.
  Backends.register_loader(:mlx) do
    require "maurograd/backends/mlx"
  rescue LoadError => e
    raise unless e.path == "maurograd/backends/mlx"

    raise LoadError, "the MLX backend is in the maurograd-mlx gem, which is not installed " \
      "(it needs mlx-c: `brew install mlx-c`, then `gem install maurograd-mlx`)"
  end

  # The old-style autograd operations, which the IR's ops are replacing
  # (Tensor's methods run on the eager emitter, Eager::Emitter; the
  # convolution, pooling, normalization and dropout ops here are next).
  # Each op class computes one function forward and its derivative
  # backward. Every op follows the same protocol (which Autograd::Node
  # follows too, so that graphs may mix both):
  #
  # - `SomeOp.apply(inputs, options)` is the entry point: it builds the op
  #   and returns the output of its `forward`.
  # - `forward` computes the output on the inputs' backend, and, when some
  #   input requires grad (outside Maurograd.no_grad), records the op as
  #   the output's `creator`, keeping what backward will need.
  # - `backward(grad_output)` receives dL/d(output) as a native array and
  #   adds dL/d(input) to every input that requires grad.
  # - `inputs` lists the input tensors: the edges Tensor#backward follows.
  #
  # The formulas of each op are in its class's description.
  module Ops
    # The backend shared by all the given tensors (nils ignored). Ops run on
    # their inputs' backend, so mixing backends in one op is an error rather
    # than a silent copy: move tensors explicitly with Tensor#to.
    #
    # @param tensors [Array<Tensor, nil>]
    # @return [Module] the backend
    # @raise [ArgumentError] if the tensors are on different backends
    def self.backend_of(*tensors)
      tensors = tensors.compact
      backend = tensors.first.backend
      tensors.each do |t|
        next if t.backend.equal?(backend)

        raise ArgumentError, "tensors on different backends (#{backend.backend_name} and #{t.backend.backend_name}) " \
          "in one operation; move them with Tensor#to first"
      end
      backend
    end

    # Whether an op's output must be recorded for backward: some input
    # requires grad (nils ignored), and recording isn't switched off by
    # Maurograd.no_grad. Every op decides through this one method.
    #
    # @param tensors [Array<Tensor, nil>]
    # @return [Boolean]
    def self.requires_grad?(*tensors)
      Maurograd.grad_enabled? && tensors.any? { |t| t&.requires_grad }
    end
  end

  class << self
    # The backend used for tensors created without an explicit backend:.
    # Starts as the MAUROGRAD_BACKEND environment variable (e.g. "mlx"), or
    # :cpu, so existing scripts can switch backend without code changes.
    #
    # @return [Module] the backend
    def backend
      @backend ||= Backends.fetch(ENV.fetch("MAUROGRAD_BACKEND", "cpu"))
    end

    # Sets the default backend for tensors created from now on. Existing
    # tensors stay where they are: move them with Tensor#to or
    # Layers::Module#to.
    #
    # @param name_or_backend [Symbol, String, Module] e.g. :cpu or :mlx
    # @raise [ArgumentError] for an unknown backend
    # @raise [LoadError] if an optional backend can't be loaded
    def backend=(name_or_backend)
      @backend = Backends.fetch(name_or_backend)
    end
  end
end
