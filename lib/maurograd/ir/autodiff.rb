module Maurograd
  module IR
    class << self
      # Reverse-mode differentiation as a transformation: from a function
      # f(params) -> results, the function
      #
      #   f_vjp(params..., cotangents...) -> one gradient per param
      #
      # where the cotangents (one per result of f, of its type) weigh the
      # results: the gradients are those of sum_k <cotangent_k, result_k>.
      # It replays f's operations, then walks them backwards, applying each
      # op's VJP rule (see OpDef::DSL#vjp) and summing the gradients of
      # values used more than once.
      #
      # Ops without a VJP rule are differentiated through their
      # decomposition; non-differentiable ops pass no gradient. Parameters
      # no gradient reaches get zeros. The result is itself a function of
      # ops with VJP rules, so it can be differentiated again.
      #
      # @param function [Function]
      # @return [Function] the VJP function, verified
      # @raise [NotImplementedError] for a differentiable op with neither a
      #   VJP rule nor a decomposition, on the path of a gradient
      # @raise [Error] for a VJP rule that gives gradients of the wrong types
      def vjp(function)
        function = decompose(function) { |op| op.vjp_rule.nil? && op.differentiable? }
        b = Builder.new
        values = {}
        function.params.each { |param| values[param.id] = b.param(param.type) }
        cotangents = function.returns.map { |value| b.param(value.type) }

        replay = function.body.map do |operation|
          result = b.emit(operation.op, *operation.operands.map { |v| values.fetch(v.id) }, **operation.attrs)
          results = result.is_a?(Array) ? result : [result]
          operation.results.zip(results).each { |old, new| values[old.id] = new }
          [operation, results]
        end

        grads = {}
        accumulate = lambda do |value, grad|
          grads[value.id] = grads.key?(value.id) ? b.add(grads[value.id], grad) : grad
        end
        function.returns.zip(cotangents).each { |value, ct| accumulate.call(values.fetch(value.id), ct) }

        replay.reverse_each do |operation, results|
          op = operation.op
          next unless op.differentiable? && results.any? { |r| grads.key?(r.id) }
          raise NotImplementedError, "#{op.name} has no gradient rule" unless op.vjp_rule

          gs = results.map { |r| grads[r.id] || zeros(b, r.type) }
          operands = operation.operands.map { |v| values.fetch(v.id) }
          vjp_with(b, op, (gs.size == 1) ? gs.first : gs, operands, results, operation.attrs).zip(operands) do |grad, operand|
            accumulate.call(operand, grad) if grad
          end
        end

        params = function.params.map { |param| values.fetch(param.id) }
        b.finish(:"#{function.name}_vjp", params.map { |param| grads[param.id] || zeros(b, param.type) })
      end

      # Runs an op's VJP rule on a builder (with the op's registry for op
      # names), and checks what it gives.
      #
      # @param b [Builder]
      # @param op [OpDef] with a VJP rule
      # @param g [Value, Array<Value>] the results' gradients
      # @param operands [Array<Value>]
      # @param results [Array<Value>]
      # @param attrs [Hash{Symbol => Object}]
      # @return [Array<Value, nil>] one gradient (or nil) per operand
      # @raise [Error] for the wrong number or types of gradients
      # @private
      def vjp_with(b, op, g, operands, results, attrs)
        args = [g, *operands]
        args.concat(results) if op.vjp_uses == :output
        grads = b.with_registry(op.registry || b.registry) { op.vjp_rule.call(b, *args, **attrs) }
        valid = grads.is_a?(Array) && grads.size == operands.size &&
          grads.zip(operands).all? { |grad, operand| grad.nil? || (grad.is_a?(Value) && grad.type == operand.type) }
        unless valid
          raise Error, "the gradient rule of #{op.name} gives #{Array(grads).map { |v| v.respond_to?(:type) ? v.type : v.inspect }.join(", ")}, " \
            "for operands #{operands.map(&:type).join(", ")}"
        end

        grads
      end

      # g summed over the axes along which a value of `shape` was broadcast
      # to g's shape: the gradient of that value.
      #
      # @param b [Builder] an op emitter
      # @param g [Value]
      # @param shape [Array<Integer>]
      # @return [Value] of the given shape
      # @private
      def sum_to(b, g, shape)
        return g if g.shape == shape

        lead = g.shape.size - shape.size
        axes = (0...lead).to_a + shape.each_index.select { |i| shape[i] == 1 && g.shape[lead + i] != 1 }.map { |i| lead + i }
        b.reshape(b.reduce_sum(g, axes: axes, keepdims: true), shape: shape)
      end

      # -1, 0 or 1, by the sign of x.
      #
      # @private
      def sign(b, x)
        zero = scalar(b, 0, x)
        b.sub(b.greater(x, zero), b.greater(zero, x))
      end

      # Zeros of a type.
      #
      # @private
      def zeros(b, type) = b.broadcast_to(b.constant(value: 0, dtype: type.dtype), shape: type.shape)
    end
  end
end
