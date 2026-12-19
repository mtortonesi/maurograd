require_relative "compiled"

module Maurograd
  # The gradients of functions, compiled: Maurograd.value_and_grad, and
  # Maurograd.grad's function form.
  #
  # The function is traced with the arguments to differentiate requiring
  # grad, and its gradients are taken in the trace with Maurograd.grad, so
  # the backward ops are the ones eager runs (and the results eager's, bit
  # for bit); the whole is compiled (Maurograd.compile), traced once per
  # argument types.
  module ValueAndGrad
    module_function

    # A Compiled computing a function's value and gradients (see
    # Maurograd.value_and_grad).
    #
    # @param argnums [Integer, Array<Integer>] the arguments to
    #   differentiate with respect to
    # @param has_aux [Boolean] whether the block returns [value, aux], aux
    #   not differentiated
    # @param backend [Symbol, Module, nil] where it runs
    # @param value [Boolean] whether calls return the value with the
    #   gradients, or only the gradients
    # @return [Compiled]
    # @raise [ArgumentError] for argnums that aren't non-negative Integers
    def compile(argnums: 0, has_aux: false, backend: nil, value: true, &block)
      raise ArgumentError, "a block is needed" unless block

      nums = Array(argnums)
      unless !nums.empty? && nums.all? { |i| i.is_a?(Integer) && i >= 0 } && nums.uniq.size == nums.size
        raise ArgumentError, "argnums must be a non-negative Integer or an Array of distinct ones, got #{argnums.inspect}"
      end

      name = value ? :value_and_grad : :grad
      Compiled.new(backend: backend, name: name) do |*args|
        grads, result, aux = differentiate(block, args, nums, has_aux)
        grads = grads.first unless argnums.is_a?(Array)
        if !value then has_aux ? [grads, aux] : grads
        elsif has_aux then [[result, aux], grads]
        else [result, grads]
        end
      end
    end

    # Runs the block with the arguments in nums requiring grad, and
    # differentiates its scalar result with respect to them: [gradients,
    # result, aux]. Arguments the result doesn't depend on get zeros.
    #
    # @private
    def differentiate(block, args, nums, has_aux)
      args = args.dup
      inputs = nums.map do |i|
        raise ArgumentError, "argnums: #{i} is out of range for #{args.size} arguments" if i >= args.size

        arg = args[i]
        raise ArgumentError, "argument #{i} is #{arg.dtype}: only float arguments are differentiated" if arg.dtype == :i32

        args[i] = Tensor.new(arg.data, requires_grad: true, backend: arg.backend)
      end
      out = block.call(*args)
      result, aux = has_aux ? out : [out, nil]
      if has_aux && !(out.is_a?(Array) && out.size == 2)
        raise ArgumentError, "with has_aux: true the block returns [value, aux], got #{out.class}"
      end
      unless result.is_a?(Tensor) && result.size == 1
        raise ArgumentError, "the function's value must be a Tensor with one element, got #{result.is_a?(Tensor) ? result.shape.inspect : result.class}"
      end

      grads = if result.requires_grad
        Autograd.grad(result, inputs, allow_unused: true)
      else
        Array.new(inputs.size)
      end
      grads = grads.zip(inputs).map do |g, x|
        g || Tensor.wrap(IR.zeros(Eager.emitter(x.backend), x.type).data, x.backend, x.type)
      end
      [grads, result.detach, aux]
    end
  end

  class << self
    # A function's value and its gradients with respect to some of its
    # arguments, compiled (see Maurograd.compile): traced on the first
    # call, run as one plan from then on. The block computes a scalar (a
    # loss) from Tensors; the gradients are eager's, bit for bit
    # (Maurograd.grad, traced).
    #
    #   loss_and_grads = Maurograd.value_and_grad(argnums: [0, 1]) do |w, b, x, y|
    #     Maurograd::Losses::MSE.apply(x.matmul(w) + b, y)
    #   end
    #   loss, (dw, db) = loss_and_grads.call(w, b, x, y)
    #
    # Gradients flow only to the arguments in argnums: Tensors the block
    # closes over (a model's parameters) are read at every call but not
    # differentiated, and their .grad is left alone. Arguments the value
    # doesn't depend on get zeros.
    #
    # @param argnums [Integer, Array<Integer>] the arguments to
    #   differentiate with respect to: with an Integer calls give one
    #   gradient, with an Array an Array of them
    # @param has_aux [Boolean] the block returns [value, aux], where aux
    #   (Tensors, numbers, Arrays and Hashes of them) isn't differentiated;
    #   calls then give [[value, aux], gradients]
    # @param backend [Symbol, Module, nil] where it runs
    # @yieldparam tensors [Tensor] the arguments
    # @yieldreturn [Tensor] a scalar (one element), or [value, aux]
    # @return [Compiled] whose calls give [value, gradients]
    # @raise [ArgumentError] for bad argnums
    def value_and_grad(argnums: 0, has_aux: false, backend: nil, &block)
      ValueAndGrad.compile(argnums: argnums, has_aux: has_aux, backend: backend, &block)
    end
  end
end
