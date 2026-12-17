module Maurograd
  # Reverse-mode differentiation of eager computations.
  #
  # When the eager emitter (Eager::Emitter) runs a differentiable op on
  # Tensors some of which require grad (outside Maurograd.no_grad), it
  # records a Node as the creator of the results. Tensor#backward walks
  # the recorded creators in reverse topological order and asks each for
  # its inputs' gradients: a Node runs its op's gradient (VJP) rule, the
  # same rule IR.vjp uses, on the eager emitter.
  #
  # During the migration to the IR's ops, graphs also hold the old op
  # objects (Ops::*). Nodes follow their protocol (#inputs, and
  # #backward(grad), which adds to the inputs' .grad), so one walk
  # handles both.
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

      # @return [Object, nil] a kernel's side data for backward (A2 step 4)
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
        raise NotImplementedError, "#{@op.name} has no gradient rule" unless @op.vjp_rule

        needed = @inputs.map(&:requires_grad)
        grads = IR.vjp_with(@emitter, @op, g, @inputs, @outputs || [], @attrs, needed)
        @inputs.each_with_index do |input, i|
          grad_i = grads[i]
          input.accumulate_grad(grad_i.data) if grad_i && needed[i]
        end
      end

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
      # The creators of the graph that ends at root (old ops and Nodes),
      # each with one of its results, in reverse topological order: every
      # creator comes after those that use its results. Iterative, so deep
      # graphs don't exhaust the stack.
      #
      # @param root [Tensor]
      # @return [Array<Array(Object, Tensor)>] [creator, a result of it]
      def reverse_topological(root)
        order = []
        visited = {}.compare_by_identity
        stack = [root, false]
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
            stack.push(input, false) if input.is_a?(Tensor) && input.creator && !visited[input.creator]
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
            # No gradient reached this result (a rule gave none): old ops
            # can't take nil; a multi-result Node reads all its results'.
            creator.backward(tensor.grad) if tensor.grad || creator.is_a?(Node)
          end
        end
      end
    end
  end
end
