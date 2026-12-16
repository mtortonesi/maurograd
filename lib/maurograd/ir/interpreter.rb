module Maurograd
  module IR
    # Runs a function on a backend, one operation at a time, through the
    # backend's kernel table: the semantic reference for every other way of
    # running IR. No optimization and no memory planning: every value stays
    # alive until the function returns.
    #
    #   f = IR::Builder.function(:f, x: IR.f32(2, 3)) { |b, x| b.tanh(x) }
    #   y, = IR::Interpreter.run(f, [Numo::SFloat.new(2, 3).rand], backend: :cpu)
    #
    # A backend that runs IR provides:
    # - ir_kernels: a module with one method per op, named after it, taking
    #   the operands' native arrays (in one Array for a variadic op) and
    #   then the attribute values, positionally, in the order the op
    #   declares them; it returns the
    #   result's native array (an Array of them for ops with several);
    # - ir_dtype(x): the IR dtype of a native array (nil if it has none).
    #
    # The interpreter checks the arguments and every kernel's results
    # against the types in the function.
    module Interpreter
      module_function

      # @param function [Function] its operations' ops must be OpDefs
      # @param args [Array<Object>] one native array of the backend per
      #   parameter, of the parameter's type
      # @param backend [Symbol, String, Module] the backend, or its name
      # @return [Array<Object>] one native array per returned value
      # @raise [ArgumentError] for arguments of the wrong number or type, or
      #   a backend that does not run IR
      # @raise [NotImplementedError] for an op the backend has no kernel for
      # @raise [Error] for a kernel result of the wrong type
      def run(function, args, backend: Maurograd.backend)
        backend = Backends.fetch(backend) if backend.is_a?(Symbol) || backend.is_a?(String)
        raise ArgumentError, "backend #{backend.backend_name} does not run IR" unless backend.respond_to?(:ir_kernels)

        kernels = backend.ir_kernels
        unless args.size == function.params.size
          raise ArgumentError, "@#{function.name} takes #{function.params.size} arguments, got #{args.size}"
        end

        env = {}
        function.params.zip(args).each_with_index do |(param, arg), i|
          problem = mismatch(backend, param.type, arg)
          raise ArgumentError, "@#{function.name}: argument #{i} #{problem}" if problem

          env[param.id] = arg
        end

        function.body.each do |operation|
          op = operation.op
          unless kernels.respond_to?(op.name)
            raise NotImplementedError, "backend #{backend.backend_name} has no kernel for #{op.name}"
          end

          inputs = operation.operands.map { |v| env.fetch(v.id) }
          attrs = op.attributes.keys.map { |key| operation.attrs.fetch(key) }
          output = op.variadic? ? kernels.public_send(op.name, inputs, *attrs) : kernels.public_send(op.name, *inputs, *attrs)
          outputs = (operation.results.size == 1) ? [output] : output
          operation.results.zip(outputs).each do |result, array|
            problem = mismatch(backend, result.type, array)
            raise Error, "kernel #{backend.backend_name}.#{op.name} #{problem}, in `#{operation}`" if problem

            env[result.id] = array
          end
        end

        function.returns.map { |v| env.fetch(v.id) }
      end

      # Why a native array does not fit a type, or nil if it does.
      #
      # @param backend [Module]
      # @param type [Type]
      # @param array [Object]
      # @return [String, nil]
      # @private
      def mismatch(backend, type, array)
        return "should be a native array of #{backend.backend_name}, got #{array.class}" unless backend.native?(array)

        dtype = backend.ir_dtype(array)
        return nil if dtype == type.dtype && array.shape == type.shape

        "should be #{type}, got #{dtype || "an array with no IR dtype"} of shape #{array.shape.inspect}"
      end
    end
  end
end
