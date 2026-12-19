module Maurograd
  module Optim
    # What optimizers and EMA share so that compiled code
    # (Maurograd.compile) can update parameters with them, as state.
    #
    # Their work splits in two:
    # - a Ruby part, #step_hyperparameters: the numbers for this step (the
    #   learning rate, which a scheduler may change; Adam's bias-corrected
    #   step size, from its step count), advancing their Ruby counters;
    #   compiled code runs it on every call, outside the compiled function,
    #   and passes the numbers in;
    # - an array part, the update functions (Updates) on the parameters,
    #   their gradients and the state arrays declared with
    #   .state_arrays (momentum, moment estimates, averages): traced once,
    #   the state arrays read and written back at every call.
    #
    # @private
    module Compilable
      # @private
      def self.included(base)
        base.extend(ClassMethods)
      end

      # Declaring state arrays.
      module ClassMethods
        # Declares instance variables holding per-parameter state: Arrays
        # of native arrays or nils, one per parameter (@velocities for
        # @params[i] at index i).
        #
        # @param names [Array<Symbol>]
        # @return [Array<Symbol>] all the class's state arrays
        def state_arrays(*names)
          own_state_arrays.concat(names.map { |n| :"@#{n}" })
          state_array_names
        end

        # The state arrays declared by this class and its ancestors, as
        # instance variable names.
        #
        # @return [Array<Symbol>]
        def state_array_names
          inherited = superclass.respond_to?(:state_array_names) ? superclass.state_array_names : []
          inherited + own_state_arrays
        end

        private

        def own_state_arrays = (@own_state_arrays ||= [])
      end

      # The tensors compiled code with this object as state reads and
      # changes (see Trace.capture): its parameters.
      #
      # @return [Array<Tensor>]
      def params_for_trace = @params

      # The instance variables of its state arrays (see .state_arrays).
      #
      # @return [Array<Symbol>]
      def trace_array_names = self.class.state_array_names

      # The numbers of the next step, advancing the object's Ruby state
      # (counters): called once per step, by the step itself and, for
      # compiled code, at every call, once per step the code takes.
      #
      # @return [Hash{Symbol => Numeric}]
      def step_hyperparameters = {}

      # The instance variables, with Arrays and Hashes copied: a trace
      # runs the step on traced values, and puts them back afterwards
      # (#trace_restore).
      #
      # @return [Hash{Symbol => Object}]
      def trace_snapshot
        instance_variables.to_h do |ivar|
          value = instance_variable_get(ivar)
          [ivar, (value.is_a?(Array) || value.is_a?(Hash)) ? value.dup : value]
        end
      end

      # Puts back the instance variables of a #trace_snapshot.
      #
      # @param snapshot [Hash{Symbol => Object}]
      # @return [void]
      def trace_restore(snapshot)
        snapshot.each { |ivar, value| instance_variable_set(ivar, value) }
      end

      private

      # The step's hyperparameters, from #step_hyperparameters: numbers,
      # or, while tracing, inputs of the traced function (zeros stay
      # numbers, for which the update functions skip their term).
      def next_hyperparameters
        hypers = step_hyperparameters
        trace = Trace.current
        trace ? trace.hyperparameters(self, hypers) : hypers
      end

      # A hyperparameter as a scalar Tensor of a dtype for the update
      # functions: a constant, or, while tracing, the function's input.
      def scalar(x, emitter, dtype)
        x.is_a?(Numeric) ? emitter.constant(value: x.to_f, dtype: dtype) : x.tensor(dtype)
      end
    end
  end
end
