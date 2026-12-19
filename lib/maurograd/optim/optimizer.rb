require_relative "compilable"

module Maurograd
  # Optimizers, which update parameters from their gradients, and what
  # goes with them: learning-rate schedules and weight averaging.
  module Optim
    # Base class for optimizers.
    #
    # Holds the list of parameters to optimize and implements what every
    # optimizer shares (zero_grad). Subclasses implement #step.
    #
    # Optimizers that need per-parameter state (momentum buffers, Adam's moment
    # estimates, ...) keep it in plain arrays aligned with @params: state for
    # @params[i] lives at index i. That keeps Tensor itself free of any
    # optimizer-specific fields.
    #
    # The update math itself is in Updates, pure functions that subclasses
    # run on the eager emitter of each parameter's backend.
    class Optimizer
      include Compilable

      # @return [Array<Tensor>] the parameters to optimize
      attr_reader :params

      # The learning rate, which LRScheduler subclasses set at every step.
      # Every optimizer keeps it in @lr.
      attr_writer :lr

      # @param params [Array<Tensor>] e.g. model.parameters
      def initialize(params)
        @params = params
      end

      # Reset gradients of all parameters to zero.
      #
      # This mirrors PyTorch's optimizer.zero_grad().
      #
      # @return [void]
      def zero_grad
        @params.each(&:zero_grad)
      end

      # Updates the parameters from their gradients. Parameters without a
      # gradient are skipped. Subclasses implement #apply_step (and
      # #step_hyperparameters, when they have numbers that change from step
      # to step), or #step itself, which then isn't compiled as a step
      # (Maurograd.compile bakes in its numbers).
      #
      # @return [void]
      # @raise [NotImplementedError] unless a subclass implements it
      def step
        apply_step(next_hyperparameters)
        eval_params!
      end

      private

      # The array part of a step: updates the parameters with the
      # hyperparameters of #step_hyperparameters (numbers, or traced inputs).
      #
      # @param _hypers [Hash{Symbol => Numeric, Trace::Hyperparameter}]
      # @return [void]
      def apply_step(_hypers)
        raise NotImplementedError, "#{self.class} must implement #step"
      end

      # Lazy backends (MLX) only record the update; computing the new
      # parameter values right away keeps each step's graph from being
      # chained onto the next one. A no-op on the CPU backend.
      def eval_params!
        @params.group_by(&:backend).each { |backend, ps| backend.eval(ps.map(&:data)) }
      end

      # Runs the block for each parameter to update (see
      # #each_updatable_param), with its backend's emitter and the step's
      # hyperparameters as scalar Tensors of its dtype, made once per
      # backend and dtype rather than once per parameter. Zeros stay
      # numbers (0.0), for which the update functions skip their term.
      #
      # @param hypers [Hash{Symbol => Numeric, Trace::Hyperparameter}]
      # @yieldparam param [Tensor]
      # @yieldparam grad [native array]
      # @yieldparam index [Integer]
      # @yieldparam emitter [Eager::Emitter]
      # @yieldparam scalars [Hash{Symbol => Tensor, Float}]
      def each_update(hypers)
        made = {}.compare_by_identity
        each_updatable_param do |p, grad, i|
          bk = p.backend
          dtype = p.type.dtype
          emitter = Eager.emitter(bk)
          scalars = ((made[bk] ||= {})[dtype] ||= hypers.transform_values do |x|
            (x.is_a?(Numeric) && x.zero?) ? 0.0 : scalar(x, emitter, dtype)
          end)
          yield p, grad, i, emitter, scalars
        end
      end

      # A native array (parameter data, gradient or state) as a Tensor for
      # an update function, of the given type (nil: computed from the
      # array, which checks its dtype); nil for nil.
      def operand(array, backend, type = nil)
        array && Tensor.wrap(array, backend, type)
      end

      # Yields [param, grad, index] for each parameter that should be updated:
      # it requires grad and already has one (grad=nil means it never took
      # part in a backward pass yet, so there's nothing to apply).
      def each_updatable_param
        @params.each_with_index do |p, i|
          next unless p.requires_grad
          next if p.grad.nil?

          yield p, p.grad, i
        end
      end
    end
  end
end
