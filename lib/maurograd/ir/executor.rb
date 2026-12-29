module Maurograd
  module IR
    # Runs a function on a backend fast: the function is planned once, into
    # a Ruby method that calls the backend's kernels one after the other,
    # and the plan then runs as often as needed.
    #
    #   f = IR::Builder.function(:f, x: IR.f32(2, 3)) { |b, x| b.tanh(b.exp(x)) }
    #   executor = IR::Executor.new(f, backend: :cpu)
    #   y, = executor.call(Maurograd::CPU.array([[1, 2, 3], [4, 5, 6]], :f32))
    #
    # Planning:
    # - the ops the backend has no kernel for are replaced by their
    #   decompositions (IR.decompose), once;
    # - each value lives in a local variable of the plan, set to nil after
    #   its last use, so the backend can free its array while the plan runs
    #   (values the function returns are kept). Where the kernel table has a
    #   `release` kernel, the plan first releases the array, unless it is
    #   an argument: its memory is free then, not when Ruby collects
    #   garbage. Side data goes the same way, to `release_saved`;
    # - side data: where an op whose kernel table has an `<op>_saving`
    #   kernel (conv2d, maxpool2d, batchnorm2d, group_norm) is followed by
    #   its gradient op (conv2d_weight_grad, maxpool2d_grad,
    #   batchnorm2d_grad, group_norm_grad), or batchnorm2d by
    #   batchnorm2d_statistics, on the same input, with the same
    #   attributes, the plan runs the forward's `_saving` kernel and hands
    #   what it keeps (a copy of the input, an argmax, normalization
    #   statistics) to the gradient's `_using` kernel, as eager mode does
    #   between an op and its gradient; where `_using` declines (it checks
    #   its inputs), the plain kernel runs;
    # - where an op's kernel has to wait for the GPU to check the values it
    #   is given, the kernel table can have an `<op>_unchecked` kernel too
    #   (one_hot's, on CUDA): the plan runs that one, unless it checks
    #   (`check: true`).
    #
    # Results are the same as the interpreter's (IR::Interpreter, the
    # reference), bit for bit: the same kernels run on the same arrays, in
    # the same order. Unlike the interpreter, the executor checks neither
    # arguments nor results, unless asked to (`check: true`, by default
    # Eager.check?, MAUROGRAD_CHECK=1): then it checks every one, as the
    # interpreter does.
    class Executor
      # Forward ops with side data, and the ops that can use it.
      SIDE_DATA = {conv2d: %i[conv2d_weight_grad], maxpool2d: %i[maxpool2d_grad],
                   batchnorm2d: %i[batchnorm2d_statistics batchnorm2d_grad], group_norm: %i[group_norm_grad]}.freeze

      # Attribute values written into the plan's source as they are.
      LITERALS = [Integer, Symbol, TrueClass, FalseClass, NilClass].freeze

      # @return [Function] the function the plan runs: the given one, with
      #   the ops the backend has no kernel for decomposed
      attr_reader :function

      # @return [Module] the backend
      attr_reader :backend

      # @return [String] the plan, as the source of a Ruby method
      attr_reader :source

      # @return [Integer] the number of ops that get side data from their
      #   forward op
      attr_reader :paired

      # @param function [Function]
      # @param backend [Symbol, String, Module] the backend, or its name
      # @param check [Boolean] whether to check the arguments and every
      #   kernel's results against the function's types
      # @raise [ArgumentError] for a backend that does not run IR
      # @raise [NotImplementedError] for an op the backend has no kernel
      #   for and that has no decomposition
      def initialize(function, backend: Maurograd.backend, check: Eager.check?)
        backend = Backends.fetch(backend) if backend.is_a?(Symbol) || backend.is_a?(String)
        raise ArgumentError, "backend #{backend.backend_name} does not run IR" unless backend.respond_to?(:ir_kernels)

        @backend = backend
        @kernels = backend.ir_kernels
        @check = check
        @function = IR.decompose(function) { |op| !@kernels.respond_to?(op.name) }
        missing = @function.body.map(&:op).uniq.reject { |op| @kernels.respond_to?(op.name) }
        unless missing.empty?
          raise NotImplementedError, "backend #{backend.backend_name} has no kernel for #{missing.map(&:name).join(", ")}"
        end

        @constants = []
        @types = []
        @source = plan
        singleton_class.class_eval(@source, "(plan of @#{@function.name})", 1)
      end

      # Runs the plan.
      #
      # @param args [Array<Object>] one native array of the backend per
      #   parameter, of the parameter's type
      # @return [Array<Object>] one native array per returned value
      # @raise [ArgumentError] for the wrong number of arguments (or, when
      #   checking, of the wrong type)
      # @raise [Error] when checking, for a kernel result of the wrong type
      def call(*args) = run(args)

      # Runs the plan, with the arguments in one Array (see #call).
      #
      # @param args [Array<Object>]
      # @return [Array<Object>]
      def run(args)
        unless args.size == @function.params.size
          raise ArgumentError, "@#{@function.name} takes #{@function.params.size} arguments, got #{args.size}"
        end

        check_args(args) if @check
        execute(args)
      end

      # @return [String]
      def inspect = "#<#{self.class.name} @#{@function.name} on #{@backend.backend_name}: #{@function.body.size} ops, #{@paired} paired>"

      private

      # The steps the plan runs, in order: the function's operations. A
      # subclass may give others (objects with #operands and #results, which
      # its #statement writes), as Codegen::FusedExecutor gives fused groups.
      def steps = @function.body

      # The plan's source: a method `execute(args)`.
      def plan
        body = @steps = steps
        last_use = last_uses(body)
        returned = @function.returns.to_h { |v| [v.id, true] }
        saving, using = pair_side_data(body)
        frees = Hash.new { |h, k| h[k] = [] }
        last_use.each { |id, index| frees[index] << id unless returned[id] }
        side_frees = Hash.new { |h, k| h[k] = [] }
        using.each_with_object({}) { |(index, slot), last| last[slot] = index }.each { |slot, index| side_frees[index] << slot }
        @paired = using.size

        releases = @kernels.respond_to?(:release)
        given = @function.params.to_h { |v| [v.id, true] }

        lines = ["def execute(args)", "  k = @kernels", "  c = @constants"]
        @function.params.each_with_index do |param, i|
          lines << "  v#{param.id} = args[#{i}]" if last_use.key?(param.id) || returned[param.id]
        end
        body.each_with_index do |operation, index|
          lines << "  #{statement(operation, index, saving, using, last_use, returned)}"
          operation.results.each { |r| lines << "  chk(v#{r.id}, #{type_slot(r.type)}, #{index})" if @check && used?(r, last_use, returned) }
          if releases
            made = frees[index].reject { |id| given[id] }
            lines << "  k.release(#{made.map { |id| "v#{id}" }.join(", ")})" unless made.empty?
            side_frees[index].each { |slot| lines << "  k.release_saved(s#{slot})" }
          end
          gone = frees[index] + side_frees[index].map { |s| "s#{s}" }
          lines << "  #{gone.map { |id| id.is_a?(String) ? id : "v#{id}" }.join(" = ")} = nil" unless gone.empty?
        end
        lines << "  [#{@function.returns.map { |v| "v#{v.id}" }.join(", ")}]"
        lines << "end"
        lines.join("\n")
      end

      # The operation's line of the plan.
      def statement(operation, index, saving, using, last_use, returned)
        op = operation.op
        operands = operation.operands.map { |v| "v#{v.id}" }
        operands = ["[#{operands.join(", ")}]"] if op.variadic?
        attrs = op.attributes.keys.map { |key| literal(operation.attrs.fetch(key)) }
        args = (operands + attrs).join(", ")
        results = operation.results.map { |r| used?(r, last_use, returned) ? "v#{r.id}" : "_" }
        targets = results.join(", ")
        if (slot = saving[index])
          targets = (results.size == 1) ? "#{targets}, s#{slot}" : "(#{targets}), s#{slot}"
          "#{targets} = k.#{op.name}_saving(#{args})"
        elsif (slot = using[index])
          "#{targets} = k.#{op.name}_using(s#{slot}, #{args}) || k.#{op.name}(#{args})"
        elsif results.all?("_")
          "k.#{op.name}(#{args})"
        else
          "#{targets} = k.#{kernel(op)}(#{args})"
        end
      end

      # The name of the kernel that runs the op.
      def kernel(op)
        unchecked = :"#{op.name}_unchecked"
        (!@check && @kernels.respond_to?(unchecked)) ? unchecked : op.name
      end

      def used?(result, last_use, returned) = last_use.key?(result.id) || returned.key?(result.id)

      # Value id => index of the last operation that reads it.
      def last_uses(body)
        last = {}
        body.each_with_index { |operation, index| operation.operands.each { |v| last[v.id] = index } }
        last
      end

      # [forward index => side-data slot, gradient index => slot], for the
      # forward/gradient pairs the kernel table has `_saving` and `_using`
      # kernels for.
      def pair_side_data(body)
        saving = {}
        using = {}
        open = [] # [forward operation, slot]
        body.each_with_index do |operation, index|
          next unless operation.is_a?(Operation)

          name = operation.op.name
          if SIDE_DATA.key?(name) && @kernels.respond_to?(:"#{name}_saving")
            open << [operation, index]
          elsif (forward = open.reverse.find { |f, _| SIDE_DATA[f.op.name].include?(name) && pairs?(f, operation) }) &&
              @kernels.respond_to?(:"#{name}_using")
            using[index] = (saving[forward.last] ||= saving.size)
          end
        end
        [saving, using]
      end

      # Whether a gradient operation reads what its forward operation read:
      # the same values for the operands both name (x, gamma), the same
      # attributes both have.
      def pairs?(forward, gradient)
        names = forward.op.operand_names & gradient.op.operand_names
        return false unless names.include?(:x)

        same_operands = names.all? do |name|
          forward.operands[forward.op.operand_names.index(name)].equal?(gradient.operands[gradient.op.operand_names.index(name)])
        end
        same_operands && (forward.attrs.keys & gradient.attrs.keys).all? { |key| forward.attrs[key] == gradient.attrs[key] }
      end

      # An attribute value in the plan's source: as a literal, or from the
      # plan's constants.
      def literal(value)
        return value.inspect if LITERALS.any? { |kind| value.is_a?(kind) }
        return value.inspect if value.is_a?(Float) && value.finite?

        @constants << value
        "c[#{@constants.size - 1}]"
      end

      def type_slot(type)
        @types << type
        @types.size - 1
      end

      def check_args(args)
        @function.params.zip(args).each_with_index do |(param, arg), i|
          problem = Interpreter.mismatch(@backend, param.type, arg)
          raise ArgumentError, "@#{@function.name}: argument #{i} #{problem}" if problem
        end
      end

      def chk(array, type_index, index)
        problem = Interpreter.mismatch(@backend, @types[type_index], array)
        return unless problem

        step = @steps[index]
        what = step.is_a?(Operation) ? "kernel #{@backend.backend_name}.#{step.op.name}" : step.to_s.lines.first.chomp
        raise Error, "#{what} #{problem}, in `#{step}`"
      end
    end
  end
end
