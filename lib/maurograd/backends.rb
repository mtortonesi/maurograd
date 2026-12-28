require_relative "grad_mode"

module Maurograd
  # Compute backends: where tensor data lives and which code runs the math.
  #
  # Maurograd's engine (Tensor, the eager emitter, autograd) is the same
  # for every backend. What a backend provides is the array type stored in
  # Tensor#data / Tensor#grad (its "native" arrays) and the code that
  # computes on them. Backends::CPU is the reference implementation (the
  # maurograd_cpu C extension); see it for the full interface, documented
  # method by method.
  #
  # The contract has three parts:
  #
  # 1. A kernel table (`ir_kernels`): one method per IR op, which the eager
  #    emitter and IR::Interpreter call (see IR::Interpreter), and
  #    `ir_dtype`, the IR dtype of a native array. An op without a kernel
  #    runs as its decomposition. A backend whose memory Ruby's garbage
  #    collector shouldn't be left to free can add `release` and
  #    `release_saved` (see IR::Executor and Backends::CUDA::Kernels).
  #
  # 2. Native arrays support Ruby arithmetic directly: + - * / ** and unary
  #    minus, between two arrays (with NumPy-style broadcasting) and between
  #    an array and a Numeric on either side.
  #
  # 3. Array utilities (creation, reductions, reshaping, math functions,
  #    conversion to/from host memory) are methods on the backend object:
  #    `tensor.backend.sum(x, axis: 1)`.
  #
  # Usage:
  #
  #   Maurograd.backend = :mlx          # default for tensors created from now on
  #   model.to(:mlx)                    # move an existing model's parameters
  #   t = Maurograd::Tensor.new(data, backend: :cpu)
  #
  # In the documentation, "native array" is the type of a backend's arrays:
  # Maurograd::CPU::Array on CPU, Backends::Ruby::Array on the Ruby
  # backend (plain Ruby, the semantic reference), Maurograd::MLX::Array on
  # MLX, Maurograd::CUDA::Array on CUDA. Host arrays, which every backend
  # converts from and to (#from, #to_host), are Maurograd::CPU::Array.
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

  # The CUDA backend ships the same way, in the maurograd-cuda gem (it needs
  # the CUDA toolkit and an NVIDIA GPU).
  Backends.register_loader(:cuda) do
    require "maurograd/backends/cuda"
  rescue LoadError => e
    raise unless e.path == "maurograd/backends/cuda"

    raise LoadError, "the CUDA backend is in the maurograd-cuda gem, which is not installed " \
      "(it needs an NVIDIA GPU and the CUDA toolkit: install that, then `gem install maurograd-cuda`)"
  end

  # The Ruby backend (plain Ruby, no native code of its own) is loaded the
  # first time it is asked for.
  Backends.register_loader(:ruby) do
    require_relative "backends/ruby"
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
    # @param name_or_backend [Symbol, String, Module] e.g. :cpu, :ruby or :mlx
    # @raise [ArgumentError] for an unknown backend
    # @raise [LoadError] if an optional backend can't be loaded
    def backend=(name_or_backend)
      @backend = Backends.fetch(name_or_backend)
    end
  end
end
