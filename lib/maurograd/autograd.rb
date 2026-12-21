module Maurograd
  # Reverse-mode differentiation of eager computations.
  #
  # When the eager emitter (Eager::Emitter) runs a differentiable op on
  # Tensors some of which require grad (outside Maurograd.no_grad), it
  # records a Node as the creator of the results. Tensor#backward walks
  # the recorded creators in reverse topological order and asks each for
  # its inputs' gradients: a Node runs its op's gradient (VJP) rule, the
  # same rule IR.vjp uses, on the eager emitter, and adds them to their
  # .grad.
  #
  # Maurograd.grad computes gradients without touching any .grad, and with
  # create_graph: true records the gradient computation itself, so that the
  # gradients can be differentiated again (gradient penalties, Hessian-vector
  # products).
  module Autograd
    # How one op's results were computed from Tensors, for backward.
    class Node
      # @return [IR::OpDef]
      attr_reader :op

      # @return [Array<Tensor>] the operands
      attr_reader :inputs

      # @return [Hash{Symbol => Object}] the normalized attributes
      attr_reader :attrs

      # @return [Array<IR::Type>] the results' types
      attr_reader :types

      # @return [Array<Tensor>, nil] the results, kept only when the rule
      #   needs them (vjp uses: :output) or the op has several (nil otherwise,
      #   so that a node keeps no more than its inputs alive)
      attr_accessor :outputs

      # @return [Object, nil] the side data a kernel kept for the gradient
      #   rule (see Eager::Emitter#with_saved), or nil
      attr_accessor :saved

      # @param emitter [Eager::Emitter] runs the gradient rule
      # @param op [IR::OpDef] with a gradient rule (or none: backward raises)
      # @param inputs [Array<Tensor>]
      # @param attrs [Hash{Symbol => Object}] normalized
      # @param types [Array<IR::Type>] of the results
      def initialize(emitter, op, inputs, attrs, types)
        @emitter = emitter
        @op = op
        @inputs = inputs
        @attrs = attrs
        @types = types
        @outputs = nil
        @saved = nil
      end

      # Whether the node must keep its results.
      #
      # @return [Boolean]
      def keeps_outputs? = @op.vjp_uses == :output || @types.size > 1

      # Adds the gradients of the inputs that require grad to their .grad,
      # given the results' gradients. Called by Tensor#backward (with
      # recording off) once every use of the results has contributed.
      #
      # @param grad [native array, nil] dL/d(result) for a single-result
      #   op; ignored for a multi-result one, whose results' .grad are read
      #   (zeros for those without)
      # @return [void]
      # @raise [NotImplementedError] if the op has no gradient rule
      def backward(grad)
        g = gradients(grad)
        return unless g

        needed = @inputs.map(&:requires_grad)
        grads = vjp(g, needed)
        @inputs.each_with_index do |input, i|
          grad_i = grads[i]
          input.accumulate_grad(grad_i.data) if grad_i && needed[i]
        end
      end

      # The inputs' gradients as Tensors, given the results' (recorded if
      # gradient recording is on, as Autograd.grad's create_graph wants).
      #
      # @param g [Tensor, Array<Tensor>] the result's gradient, or an Array
      #   with every result's for a multi-result op
      # @param needed [Array<Boolean>] which inputs need one
      # @return [Array<Tensor, nil>] aligned with inputs (nil where not
      #   needed, or where the rule gives none)
      # @raise [NotImplementedError] if the op has no gradient rule
      # @private
      def vjp(g, needed)
        raise NotImplementedError, "#{@op.name} has no gradient rule" unless @op.vjp_rule

        @emitter.with_saved(@saved) { IR.vjp_with(@emitter, @op, g, @inputs, @outputs || [], @attrs, needed) }
      end

      # @return [String] the op's name, as #<Maurograd::Autograd::Node add>
      def inspect = "#<#{self.class.name} #{@op.name}>"

      private

      # The results' gradients as Tensors (one, or an Array for a
      # multi-result op), or nil if none reached them.
      def gradients(grad)
        backend = @emitter.backend
        if @types.size == 1
          grad && Tensor.wrap(Tensor.to_native(grad, backend), backend, @types.first)
        else
          grads = @outputs.map(&:grad)
          return nil if grads.none?

          grads.zip(@types).map do |array, type|
            array ? Tensor.wrap(Tensor.to_native(array, backend), backend, type) : IR.zeros(@emitter, type)
          end
        end
      end
    end

    class << self
      # The creators (Nodes) of the graph that ends at root,
      # each with one of its results, in reverse topological order: every
      # creator comes after those that use its results. Iterative, so deep
      # graphs don't exhaust the stack.
      #
      # @param roots [Tensor, Array<Tensor>]
      # @return [Array<Array(Object, Tensor)>] [creator, a result of it]
      def reverse_topological(roots)
        order = []
        visited = {}.compare_by_identity
        stack = []
        (roots.is_a?(Array) ? roots : [roots]).reverse_each { |root| stack.push(root, false) if root.creator }
        until stack.empty?
          expanded = stack.pop
          tensor = stack.pop
          creator = tensor.creator
          if expanded
            order << [creator, tensor]
            next
          end
          next if visited[creator]

          visited[creator] = true
          stack.push(tensor, true)
          creator.inputs.each do |input|
            stack.push(input, false) if input.creator && !visited[input.creator]
          end
        end
        order.reverse!
      end

      # Propagates the gradients accumulated in root.grad back to the
      # leaves, through every creator of the graph, with recording off.
      #
      # @param root [Tensor] with a creator, and its gradient in .grad
      # @return [void]
      def backpropagate(root)
        return unless root.creator

        order = reverse_topological(root)
        Maurograd.no_grad do
          order.each do |creator, tensor|
            # (A multi-result node reads all its results' gradients.)
            creator.backward(tensor.grad)
          end
        end
      end

      # (see Maurograd.grad)
      def grad(outputs, inputs, grad_outputs: nil, create_graph: false, allow_unused: false)
        single = !inputs.is_a?(Array)
        outputs = listed(outputs, "outputs")
        inputs = listed(inputs, "inputs")
        inputs.each_with_index do |input, i|
          raise ArgumentError, "input #{i} does not require grad" unless input.requires_grad
        end
        grad_outputs = grad_outputs.is_a?(Array) ? grad_outputs : Array.new(outputs.size, grad_outputs)
        raise ArgumentError, "#{grad_outputs.size} grad_outputs for #{outputs.size} outputs" unless grad_outputs.size == outputs.size

        grads = {}.compare_by_identity
        with_recording(create_graph) do
          outputs.zip(grad_outputs).each_with_index do |(output, given), i|
            raise ArgumentError, "output #{i} does not require grad" unless output.requires_grad

            accumulate(grads, output, initial_gradient(output, given))
          end
          propagate(grads, outputs, inputs.to_h { |t| [t, true] }.compare_by_identity)
        end

        results = inputs.each_with_index.map do |input, i|
          grads[input] || (allow_unused ? nil : raise(ArgumentError, "input #{i} was not used to compute the outputs (see allow_unused:)"))
        end
        single ? results.first : results
      end

      private

      # A Tensor or an Array of them, as an Array.
      def listed(tensors, what)
        list = tensors.is_a?(Array) ? tensors : [tensors]
        raise ArgumentError, "#{what} must be Tensors, got #{tensors.inspect}" unless !list.empty? && list.all?(Tensor)

        list
      end

      # An output's starting gradient: the one given (a Tensor, used as it
      # is, so it may itself be differentiated through, or an array), or
      # ones for a scalar.
      def initial_gradient(output, given)
        if given.is_a?(Tensor)
          unless given.type == output.type && given.backend.equal?(output.backend)
            raise ArgumentError, "the gradient is a #{given.type} on #{given.backend.backend_name}, " \
              "the output a #{output.type} on #{output.backend.backend_name}"
          end
          return given
        end

        Tensor.wrap(output.__send__(:initial_gradient, given), output.backend, output.type)
      end

      # Adds a gradient to a tensor's in grads (recorded under create_graph).
      def accumulate(grads, tensor, grad)
        previous = grads[tensor]
        grads[tensor] = previous ? Eager.emitter(tensor.backend).add(previous, grad) : grad
      end

      # Runs the gradient rules of the creators between the outputs and the
      # targets (the inputs), consumers first, gathering gradients in grads.
      def propagate(grads, outputs, targets)
        order = reverse_topological(outputs)
        # The creators some target was used by, directly or not: only
        # their rules run, and only for those inputs.
        relevant = {}.compare_by_identity
        order.reverse_each do |creator, _|
          relevant[creator] = creator.inputs.any? { |t| targets[t] || (t.creator && relevant[t.creator]) }
        end
        order.each do |creator, tensor|
          next unless relevant[creator]

          g = result_gradients(grads, creator, tensor)
          next unless g

          needed = creator.inputs.map { |t| (t.requires_grad && (targets[t] || (t.creator && relevant[t.creator]))) ? true : false }
          creator.vjp(g, needed).each_with_index do |grad, i|
            accumulate(grads, creator.inputs[i], grad) if grad && needed[i]
          end
        end
      end

      # A creator's results' gradients (as Node#vjp takes them), or nil if
      # none reached them.
      def result_gradients(grads, creator, tensor)
        return grads[tensor] if creator.types.size == 1

        given = creator.outputs.map { |t| grads[t] }
        return nil if given.none?

        given.zip(creator.types).map { |g, type| g || IR.zeros(Eager.emitter(tensor.backend), type) }
      end

      # Runs the block with gradient recording on (create_graph) or off.
      def with_recording(on, &block) = on ? Maurograd.enable_grad(&block) : Maurograd.no_grad(&block)
    end
  end
end

module Maurograd
  class << self
    # The gradients of outputs with respect to inputs, as Tensors, without
    # touching any .grad: d(sum_k <grad_outputs[k], outputs[k]>)/d(input).
    #
    #   x = Maurograd::Tensor.new([1.0, 2.0], requires_grad: true)
    #   y = (x * x * x).sum
    #   dx = Maurograd.grad(y, x, create_graph: true)   # 3x^2, differentiable
    #   Maurograd.grad(dx.sum, x)                        # 6x
    #
    # With create_graph: true the gradient computation is recorded, so the
    # gradients can be differentiated in turn (a gradient penalty's
    # backward, Hessian-vector products); otherwise they require no grad.
    # The graph is kept either way: it can be differentiated again.
    #
    # @overload grad(outputs, inputs, grad_outputs: nil, create_graph: false, allow_unused: false)
    #   @param outputs [Tensor, Array<Tensor>] that require grad
    #   @param inputs [Tensor, Array<Tensor>] that require grad (leaves or not)
    #   @param grad_outputs [Tensor, native array, Array, nil] each output's
    #     gradient (one per output in an Array); nil: ones, for scalar outputs
    #   @param create_graph [Boolean] record the gradient computation
    #   @param allow_unused [Boolean] give nil for an input the outputs
    #     don't depend on, instead of raising
    #   @return [Tensor, Array<Tensor, nil>] one per input (a Tensor for a
    #     single input given as a Tensor)
    #   @raise [ArgumentError] for inputs or outputs that don't require grad,
    #     an unused input (unless allow_unused), mismatched gradients, or an
    #     omitted gradient of a non-scalar output
    #   @raise [NotImplementedError] through an op without a gradient rule
    #     (such as maxpool2d_grad, in second derivatives through max pooling)
    #
    # @overload grad(argnums: 0, has_aux: false, backend: nil) { |*args| ... }
    #   The function form: a compiled function giving the gradients of
    #   the block's scalar result with respect to its arguments (see
    #   Maurograd.value_and_grad, which gives the result too).
    #
    #     dloss = Maurograd.grad(argnums: [0, 1]) { |w, b, x| ((x.matmul(w) + b)**2).mean }
    #     dw, db = dloss.call(w, b, x)
    #
    #   @return [Compiled]
    def grad(*args, **options, &block)
      if block
        raise ArgumentError, "Maurograd.grad with a block takes only argnums:, has_aux: and backend:" unless args.empty?

        return ValueAndGrad.compile(**options, value: false, &block)
      end
      raise ArgumentError, "wrong number of arguments (given #{args.size}, expected 2)" unless args.size == 2

      Autograd.grad(*args, **options)
    end
  end
end
