module Maurograd
  # Eager execution of the IR's ops: the op emitter that runs each op on
  # Tensors as it is emitted, through the backend's kernel table, instead
  # of recording it in a function as IR::Builder does. Gradient rules,
  # decompositions and IR::Compositions are written against an op emitter,
  # so the same code runs eagerly here and is traced into IR there.
  #
  #   e = Maurograd::Eager.emitter(:cpu)
  #   y = e.add(x, e.exp(x))                   # Tensors in, Tensors out
  #   z = Maurograd::IR::Compositions.softplus(e, x)
  #
  # Each call is checked as the builder checks it: the attributes are
  # normalized and the result types inferred, with the same errors. Both
  # depend only on the op, the operand types and the attributes, so they
  # are memoized per call signature (types are interned, see Type.intern,
  # and compared by identity): a repeated call costs a few Hash lookups. An op
  # with no kernel on the backend (or whose kernel raises
  # NotImplementedError, as the CPU's f32-only C kernels do on f64) runs
  # its decomposition, op by op, through the same emitter.
  #
  # With checking on (Eager.check = true, or MAUROGRAD_CHECK=1 in the
  # environment; the test suite turns it on) every kernel result is also
  # compared with the inferred type, as the IR interpreter does.
  #
  # When an operand requires grad and recording is on (outside
  # Maurograd.no_grad), a differentiable op records an Autograd::Node as
  # its results' creator, for Tensor#backward; an op with no gradient rule
  # of its own runs its decomposition then, whose ops record their nodes.
  module Eager
    # The most scalar constants kept per emitter (see Emitter#constant).
    CONSTANT_CACHE_SIZE = 1024

    # The most call signatures kept per emitter (then it starts afresh).
    SIGNATURE_CACHE_SIZE = 8192

    # What a call signature (op, operand types, attributes) determines:
    # the normalized attributes, the kernel's positional attribute
    # arguments, the (interned) result types, and the kernel (a Method of
    # the kernel table, or false if it has none).
    Signature = Struct.new(:attrs, :positional, :result_types, :kernel)

    # The signature cache's key for a call without attributes.
    NO_ATTRS = Object.new.freeze

    class << self
      # The emitter for a backend (one per backend, kept).
      #
      # @param backend [Symbol, String, Module] a backend name or object
      # @return [Emitter]
      # @raise [ArgumentError] for an unknown backend, or one without a kernel table
      def emitter(backend = Maurograd.backend)
        emitters = (@emitters ||= {}.compare_by_identity)
        found = emitters[backend]
        return found if found
        # A trace's backend has its trace's emitter (not kept here).
        return backend.trace.emitter if backend.is_a?(Trace::Backend)

        emitter = (emitters[Backends.fetch(backend)] ||= Emitter.new(Backends.fetch(backend)))
        # Backend objects and names (Symbols) are kept as keys too.
        emitters[backend] = emitter if backend.is_a?(Module) || backend.is_a?(Symbol)
        emitter
      end

      # Whether kernel results are checked against the inferred types.
      #
      # @return [Boolean]
      def check?
        @check = ENV["MAUROGRAD_CHECK"] == "1" if @check.nil?
        @check
      end

      # Turns the checking of kernel results on or off.
      #
      # @param value [Boolean]
      # @return [Boolean]
      def check=(value)
        @check = value ? true : false
      end
    end

    # Runs ops on the Tensors of one backend.
    class Emitter
      # @return [Module] the backend whose kernels run the ops
      attr_reader :backend

      # @return [IR::Registry] where op names are looked up
      attr_reader :registry

      # @param backend [Module] a backend with a kernel table (ir_kernels)
      # @param registry [IR::Registry]
      # @raise [ArgumentError] if the backend has no kernel table
      def initialize(backend, registry: IR.registry)
        raise ArgumentError, "backend #{backend.backend_name} does not run IR" unless backend.respond_to?(:ir_kernels)

        @backend = backend
        @kernels = backend.ir_kernels
        @registry = registry
        @default_registry = registry.equal?(IR.registry)
        @constants = {}
        @signatures = {}.compare_by_identity
        @signature_count = 0
        @kernel_methods = {}.compare_by_identity
        @saving_methods = {}.compare_by_identity
        @using_methods = {}.compare_by_identity
        @saved = nil
      end

      # Runs one op.
      #
      # @param op [Symbol, IR::OpDef]
      # @param operands [Array<Tensor>] on this emitter's backend
      # @param attrs [Hash{Symbol => Object}] the op's attributes
      # @return [Tensor, Array<Tensor>] the result, or the results of a
      #   multi-result op
      # @raise [ArgumentError] for operands or attributes the op rejects
      # @raise [NotImplementedError] if the backend can run neither the op
      #   nor its decomposition
      def emit(op, *operands, **attrs)
        op = registry.fetch(op) if op.is_a?(Symbol)
        i = 0
        while i < operands.size
          t = operands[i]
          unless t.is_a?(Tensor) && t.backend.equal?(@backend)
            # Traced Tensors mixed with others: the op is traced.
            tracing = Trace.emitter_for(operands)
            return tracing.emit(op, *operands, **attrs) if tracing && !tracing.equal?(self)

            check_operand(op, t)
          end
          i += 1
        end
        sig = signature(op, operands, attrs)
        types = sig.result_types

        record = recording?(op, operands)
        # Without a rule of its own, the op is differentiated through its
        # decomposition: its ops record their own nodes.
        return decomposition(op, operands, sig.attrs, types) if record && !op.vjp_rule && op.decompose_rule

        output, saved = run_saving_kernel(op, operands, sig) if record
        output = run_kernel(op, operands, sig) if output.nil?
        return decomposition(op, operands, sig.attrs, types) if output.nil?

        if record
          node = Autograd::Node.new(self, op, operands, sig.attrs, types)
          node.saved = saved
        end
        if types.size == 1
          check_result(op, output, types.first) if Eager.check?
          result = Tensor.wrap(output, @backend, types.first, node, self)
          node.outputs = [result] if node&.keeps_outputs?
          return result
        end

        results = output.each_with_index.map do |array, i|
          check_result(op, array, types[i]) if Eager.check?
          Tensor.wrap(array, @backend, types[i], node, self)
        end
        node.outputs = results if node
        results
      end

      # A scalar constant, as the constant op makes it, but kept: the same
      # (value, dtype) gives a Tensor sharing the same array, so constants
      # in Tensor operators, rules and compositions (x * 0.5, 1 - y) are
      # made once. Arrays are never modified in place, so sharing is safe.
      #
      # @param value [Numeric]
      # @param dtype [Symbol] :f32, :f64 or :i32
      # @return [Tensor] a 0-dimensional Tensor
      # @raise [ArgumentError] for a value the dtype can't hold (an i32 needs an Integer)
      def constant(value:, dtype: :f32)
        key = [value, dtype]
        cached = @constants[key]
        return Tensor.wrap(cached.data, @backend, cached.type) if cached

        @constants.clear if @constants.size >= CONSTANT_CACHE_SIZE
        tensor = emit(:constant, value: value, dtype: dtype)
        @constants[key] = tensor
        Tensor.wrap(tensor.data, @backend, tensor.type)
      end

      # Runs the block with a node's kernel side data offered to the
      # kernels that take it (see #run_kernel): for the node's gradient rule.
      #
      # @param saved [Object, nil] Autograd::Node#saved
      # @return [Object] the block's value
      def with_saved(saved)
        previous = @saved
        @saved = saved
        yield
      ensure
        @saved = previous
      end

      # Runs the block with op names looked up in another registry (for a
      # rule written for the ops of that registry).
      #
      # @param registry [IR::Registry]
      # @return [Object] the block's value
      def with_registry(registry)
        saved = @registry
        @registry = registry
        @default_registry = registry.equal?(IR.registry)
        yield
      ensure
        @registry = saved
        @default_registry = saved.equal?(IR.registry)
      end

      # Ops by name: e.add(x, y), e.reduce_sum(x, axes: 1). The ops of
      # IR.registry have methods of their own (defined below); others, of
      # ops defined later or of another registry, go through method_missing.
      def method_missing(name, *operands, **attrs)
        return super unless registry.key?(name)

        emit(name, *operands, **attrs)
      end

      # @param name [Symbol]
      # @param include_private [Boolean]
      # @return [Boolean]
      def respond_to_missing?(name, include_private = false) = registry.key?(name) || super

      IR.registry.each do |op|
        name = op.name
        next if method_defined?(name)

        define_method(name) do |*operands, **attrs|
          emit(@default_registry ? op : @registry.fetch(name), *operands, **attrs)
        end
      end

      private

      # Whether a call records a node: a differentiable op, an operand
      # that requires grad, recording on.
      def recording?(op, operands)
        return false unless op.differentiable?

        i = 0
        while i < operands.size
          return Maurograd.grad_enabled? if operands[i].requires_grad
          i += 1
        end
        false
      end

      def check_operand(op, tensor)
        raise ArgumentError, "#{op.name}: operands must be Tensors, got #{tensor.inspect}" unless tensor.is_a?(Tensor)
        return if tensor.backend.equal?(@backend)

        raise ArgumentError, "tensors on different backends (#{@backend.backend_name} and #{tensor.backend.backend_name}) " \
          "in one operation; move them with Tensor#to first"
      end

      # The Signature of a call: looked up by op, then by each operand's
      # (interned) type, then by the attributes as given; on a miss, the
      # attributes are normalized and the result types inferred (raising
      # what the op rejects; nothing is kept then).
      def signature(op, operands, attrs)
        node = (@signatures[op] ||= {}.compare_by_identity)
        i = 0
        while i < operands.size
          type = operands[i].type
          node = (node[type] ||= {}.compare_by_identity)
          i += 1
        end
        # Most calls have no attributes: their signature is kept under
        # NO_ATTRS, which spares hashing an (empty) Hash.
        if attrs.empty?
          node[NO_ATTRS] || (node[NO_ATTRS] = new_signature(op, operands, attrs))
        else
          by_attrs = (node[:attrs] ||= {})
          by_attrs[attrs] || (by_attrs[attrs.dup.freeze] = new_signature(op, operands, attrs))
        end
      end

      # A cache miss of #signature: the attributes normalized, the result
      # types inferred (raising what the op rejects), the kernel looked up.
      def new_signature(op, operands, attrs)
        types = operands.map(&:type)
        normalized = op.normalize_attrs(types, attrs)
        result_types = op.infer(types, normalized).map(&:interned)
        positional = op.attributes.keys.map { |key| normalized.fetch(key) }
        if (@signature_count += 1) > SIGNATURE_CACHE_SIZE
          @signatures.clear
          @signature_count = 0
        end
        Signature.new(normalized, positional, result_types, kernel_method(@kernel_methods, op, "")).freeze
      end

      # The kernel's result (an Array of them for a multi-result op), or
      # nil if the op must run its decomposition instead.
      #
      # Within #with_saved, an op whose kernel table has an `<op>_using`
      # kernel offers it the side data first: it gives the result, or nil
      # if the data doesn't apply (another input, other attributes).
      def run_kernel(op, operands, sig)
        if @saved && (using = kernel_method(@using_methods, op, "_using"))
          output = using.call(@saved, *operands.map(&:data), *sig.positional)
          return output unless output.nil?
        end

        kernel = sig.kernel
        if kernel
          begin
            return kernel.call(operands.map(&:data), *sig.positional) if op.variadic?

            # The usual arities without an intermediate Array.
            case operands.size
            when 1 then return kernel.call(operands[0].data, *sig.positional)
            when 2 then return kernel.call(operands[0].data, operands[1].data, *sig.positional)
            end
            return kernel.call(*operands.map(&:data), *sig.positional)
          rescue NotImplementedError
            raise unless op.decompose_rule
          end
        elsif !op.decompose_rule
          raise NotImplementedError, "backend #{@backend.backend_name} has no kernel for #{op.name}"
        end
        nil
      end

      # For a call that records a node: an `<op>_saving` kernel, if the
      # kernel table has one, gives [result, side data for the node's
      # gradient rule] (the CPU convolution's planes, pooling's argmax,
      # normalization's statistics), or nil where it doesn't apply.
      def run_saving_kernel(op, operands, sig)
        saving = kernel_method(@saving_methods, op, "_saving")
        return nil unless saving # false: the table has none

        saving.call(*operands.map(&:data), *sig.positional)
      end

      # The kernel table's method named after the op (and suffix), or false.
      def kernel_method(cache, op, suffix)
        method = cache[op]
        return method unless method.nil?

        name = :"#{op.name}#{suffix}"
        cache[op] = @kernels.respond_to?(name) && @kernels.method(name)
      end

      def decomposition(op, operands, attrs, result_types)
        result = IR.decompose_with(self, op, operands, attrs)
        if Eager.check?
          results = result.is_a?(Array) ? result : [result]
          unless results.all?(Tensor) && results.map(&:type) == result_types
            raise IR::Error, "the decomposition of #{op.name} gives #{results.map { |r| r.respond_to?(:type) ? r.type : r }.join(", ")}, " \
              "but #{op.name} gives #{result_types.join(", ")}"
          end
        end
        result
      end

      def check_result(op, array, type)
        problem = IR::Interpreter.mismatch(@backend, type, array)
        raise IR::Error, "kernel #{@backend.backend_name}.#{op.name} #{problem}" if problem
      end
    end
  end
end
