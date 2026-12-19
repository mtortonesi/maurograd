module Maurograd
  module IR
    # Optimization passes over IR functions. Each pass takes a function and
    # returns a new one, verified, that computes the same results, bit for
    # bit, on the backend it is meant for: passes only make exact rewrites
    # (nothing that changes a rounding, the sign of a zero, or which random
    # numbers are drawn).
    #
    #   f = IR::Passes.optimize(f, backend: :cpu)
    #
    # - canonicalize: removes ops that return their operand (a reshape,
    #   broadcast or cast to the type it has, an identity transpose, x * 1,
    #   x / 1, x + -0.0, x - 0.0, -(-x)) and merges chains (reshape of a
    #   reshape, broadcast of a broadcast, transpose of a transpose, a
    #   reshape of a broadcast scalar);
    # - fold_constants: computes the elementwise ops whose operands are all
    #   constants (scalars, or scalars broadcast), where the result is the
    #   same however the backend computes it (arithmetic, comparisons,
    #   casts: not exp, log and the like, which backends compute in
    #   different ways for different arrays), with the backend's kernels,
    #   where a constant holds the result exactly (not NaN or infinite
    #   results, nor, on the Ruby backend, f32 results it keeps in double);
    # - cse: merges operations that compute the same op on the same operands
    #   with the same attributes;
    # - dce: removes operations whose results are unused.
    #
    # Random ops (trait :rng) are never merged, removed, folded or moved:
    # each draws from the generator, and every later draw depends on it.
    module Passes
      # The passes #optimize runs, in order.
      PIPELINE = %i[canonicalize fold_constants cse dce].freeze

      # The ops fold_constants computes: those whose result, for each
      # element, is the same on every path through a backend's kernels.
      FOLDABLE = %i[add sub mul div neg abs maximum minimum greater greater_equal cast].freeze

      module_function

      # Runs the pipeline until it changes nothing (or `rounds` times).
      #
      # @param function [Function]
      # @param backend [Symbol, String, Module] the backend the function will
      #   run on (constants are folded with its kernels)
      # @param rounds [Integer]
      # @return [Function]
      def optimize(function, backend: Maurograd.backend, rounds: 4)
        backend = Backends.fetch(backend) if backend.is_a?(Symbol) || backend.is_a?(String)
        rounds.times do
          before = function
          PIPELINE.each do |pass|
            function = (pass == :fold_constants) ? fold_constants(function, backend: backend) : public_send(pass, function)
          end
          break if same?(before, function)
        end
        function
      end

      # (see Passes)
      #
      # @param function [Function]
      # @return [Function]
      def canonicalize(function)
        rewrite(function) { |b, op, operands, attrs, type| canonical(b, op, operands, attrs, type) }
      end

      # (see Passes)
      #
      # @param function [Function]
      # @param backend [Symbol, String, Module]
      # @return [Function]
      def fold_constants(function, backend: Maurograd.backend)
        backend = Backends.fetch(backend) if backend.is_a?(Symbol) || backend.is_a?(String)
        rewrite(function) { |b, op, operands, attrs, type| fold(b, backend, op, operands, attrs, type) }
      end

      # (see Passes)
      #
      # @param function [Function]
      # @return [Function]
      def cse(function)
        seen = {}
        rebuild(function) do |b, operation, operands|
          key = [operation.op, operands.map(&:id), operation.attrs]
          next seen[key] if !operation.op.trait?(:rng) && seen.key?(key)

          results = b.emit(operation.op, *operands, **operation.attrs)
          seen[key] = results unless operation.op.trait?(:rng)
          results
        end
      end

      # (see Passes)
      #
      # @param function [Function]
      # @return [Function]
      def dce(function)
        live = function.returns.to_h { |v| [v.id, true] }
        kept = function.body.reverse.select do |operation|
          next false unless operation.op.trait?(:rng) || operation.results.any? { |r| live[r.id] }

          operation.operands.each { |v| live[v.id] = true }
        end
        return function if kept.size == function.body.size

        keep = kept.to_h { |operation| [operation, true] }.compare_by_identity
        rebuild(function) do |b, operation, operands|
          keep[operation] ? b.emit(operation.op, *operands, **operation.attrs) : nil
        end
      end

      # Whether two functions are the same, but for value numbers.
      #
      # @param a [Function]
      # @param b [Function]
      # @return [Boolean]
      def same?(a, b) = a.to_s == b.to_s

      # --- Helpers ------------------------------------------------------------

      # Rebuilds a function, operation by operation: the block gets the
      # builder, the old operation and its operands' new values, and returns
      # the new value(s) of its results (nil for an operation removed, whose
      # results must then be unused).
      #
      # @private
      def rebuild(function)
        b = Builder.new(registry: function.body.first&.op&.registry || IR.registry)
        values = {}
        function.params.each { |param| values[param.id] = b.param(param.type) }
        function.body.each do |operation|
          # nil for values of removed operations: only other removed
          # operations read them.
          result = yield(b, operation, operation.operands.map { |v| values[v.id] })
          next if result.nil?

          results = result.is_a?(::Array) ? result : [result]
          operation.results.zip(results).each { |old, new| values[old.id] = new }
        end
        b.finish(function.name, function.returns.map { |v| values.fetch(v.id) })
      end

      # Rebuilds a function, offering each single-result operation to the
      # block, which returns its replacement value, or nil to keep it.
      #
      # @private
      def rewrite(function)
        rebuild(function) do |b, operation, operands|
          op = operation.op
          replaced = (operation.results.size == 1) && yield(b, op, operands, operation.attrs, operation.results.first.type)
          replaced || b.emit(op, *operands, **operation.attrs)
        end
      end

      # The value a scalar constant, or a scalar constant broadcast or
      # reshaped, holds everywhere; nil for other values.
      #
      # @private
      def splat(b, value)
        operation = b.definition(value)
        return nil unless operation

        case operation.op.name
        when :constant then operation.attrs[:value]
        when :broadcast_to, :reshape then splat(b, operation.operands.first)
        end
      end

      # The scalar a splat value broadcasts (a constant, of shape []), or nil.
      #
      # @private
      def splat_source(b, value)
        operation = b.definition(value)
        return nil unless operation
        return value if operation.op.name == :constant

        splat_source(b, operation.operands.first) if %i[broadcast_to reshape].include?(operation.op.name)
      end

      # @private
      def negative_zero?(v) = v.is_a?(Float) && v.zero? && (1.0 / v).negative?

      # Integer 0, or float +0.0.
      #
      # @private
      def positive_zero?(v) = v.is_a?(Integer) ? v.zero? : (v.is_a?(Float) && v.zero? && (1.0 / v).positive?)

      # The canonical replacement of an operation, or nil.
      #
      # @private
      def canonical(b, op, operands, attrs, type)
        x = operands.first
        inner = x && b.definition(x)
        case op.name
        when :reshape, :broadcast_to
          return x if x.type == type
          return b.emit(op, inner.operands.first, **attrs) if inner&.op&.name == op.name

          source = splat_source(b, x)
          return b.broadcast_to(source, shape: type.shape) if source && op.name == :reshape
        when :transpose
          perm = attrs[:perm]
          return x if perm == (0...perm.size).to_a
          return b.transpose(inner.operands.first, perm: perm.map { |i| inner.attrs[:perm][i] }) if inner&.op&.name == :transpose
        when :cast
          return x if x.type == type
        when :neg
          return inner.operands.first if inner&.op&.name == :neg
        when :mul
          return keep(operands[1], type) if splat(b, operands[0]) == 1
          return keep(operands[0], type) if splat(b, operands[1]) == 1
        when :div
          return keep(operands[0], type) if splat(b, operands[1]) == 1
        when :add
          zero = type.float? ? method(:negative_zero?) : method(:positive_zero?)
          return keep(operands[1], type) if zero.call(splat(b, operands[0]))
          return keep(operands[0], type) if zero.call(splat(b, operands[1]))
        when :sub
          return keep(operands[0], type) if positive_zero?(splat(b, operands[1]))
        end
        nil
      end

      # The operand, when it has the operation's type (so that it can stand
      # for its result).
      #
      # @private
      def keep(operand, type) = (operand.type == type) ? operand : nil

      # The folded replacement of an operation, or nil.
      #
      # @private
      def fold(b, backend, op, operands, attrs, type)
        return nil unless FOLDABLE.include?(op.name) && !operands.empty?

        values = operands.map { |v| splat(b, v) }
        return nil if values.any?(&:nil?)

        kernels = backend.ir_kernels
        arrays = operands.zip(values).map { |v, value| kernels.constant(value, v.dtype) }
        begin
          array = kernels.public_send(op.name, *arrays, *op.attributes.keys.map { |key| attrs.fetch(key) })
        rescue NotImplementedError
          return nil # a kernel for some dtypes only: the op stays, to fail or decompose as it would
        end
        value = backend.to_host(array).item
        value = value.to_i if type.dtype == :i32
        return nil if value.is_a?(Float) && value.nan?
        # The constant must give the very array the op gave: a backend may
        # hold more precision than its dtype between ops (the Ruby backend
        # computes f32 in double, rounding only on the way out), which a
        # constant would lose.
        return nil unless backend.to_host(kernels.sub(kernels.constant(value, type.dtype), array)).item.zero?

        constant = b.constant(value: value, dtype: type.dtype)
        type.shape.empty? ? constant : b.broadcast_to(constant, shape: type.shape)
      end
    end
  end
end
