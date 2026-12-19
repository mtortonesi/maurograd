require_relative "updates"
require_relative "compilable"

module Maurograd
  module Optim
    # An exponential moving average of parameters (Polyak averaging):
    # after each optimizer step,
    #
    #   average = decay * average + (1 - decay) * parameter
    #
    # The average is a smoother, usually better model than the last
    # iterate, which oscillates with the gradient noise: diffusion models
    # are sampled from it. With decay d it averages roughly the last
    # 1 / (1 - d) steps (1000 for 0.999).
    #
    #   ema = Optim::EMA.new(model.parameters, decay: 0.999)
    #   loop do
    #     ...; optimizer.step
    #     ema.update
    #   end
    #   ema.swap { SafeTensors.save(model.state_dict, "model.safetensors") }   # the averaged weights
    #
    # With warmup: true the decay starts small and grows toward `decay`,
    # as min(decay, (1 + n) / (10 + n)) after n updates, so the average
    # doesn't stay anchored to the random initial weights in short runs.
    #
    # The averages are native arrays, kept on each parameter's backend;
    # Module#to after creating the EMA doesn't move them.
    class EMA
      include Compilable

      state_arrays :averages

      attr_reader :params, :decay, :updates

      # @param params [Array<Tensor>] e.g. model.parameters
      # @param decay [Float] in [0, 1)
      # @param warmup [Boolean] start with a small decay that grows toward decay
      # @raise [ArgumentError] for a decay outside [0, 1)
      def initialize(params, decay: 0.999, warmup: false)
        raise ArgumentError, "decay must be in [0, 1), got #{decay}" unless decay >= 0.0 && decay < 1.0

        @params = params
        @decay = decay
        @warmup = warmup
        @updates = 0
        @averages = params.map(&:data)
      end

      # The decay of the next update.
      #
      # @return [Float]
      def current_decay = @warmup ? [@decay, (1.0 + @updates) / (10.0 + @updates)].min : @decay

      # The numbers of the next update, counting it: the decay (see
      # #current_decay).
      #
      # @return [Hash{Symbol => Numeric}]
      def step_hyperparameters
        decay = current_decay
        @updates += 1
        {decay: decay}
      end

      # Moves the averages toward the parameters' current values.
      #
      # @return [EMA] self
      def update
        d = next_hyperparameters[:decay]
        decays = {}.compare_by_identity
        @averages = @params.zip(@averages).map do |p, avg|
          bk = p.backend
          emitter = Eager.emitter(bk)
          decay = ((decays[bk] ||= {})[p.type.dtype] ||= scalar(d, emitter, p.type.dtype))
          Updates.ema(emitter, Tensor.wrap(avg, bk), Tensor.wrap(p.data, bk, p.type), decay: decay).data
        end
        # On a lazy backend each update would otherwise chain onto the
        # previous one.
        @params.zip(@averages).group_by { |p, _| p.backend }.each { |bk, pairs| bk.eval(pairs.map(&:last)) }
        self
      end

      # The averaged values, aligned with params.
      #
      # @return [Array<native array>]
      def averages = @averages.dup

      # Copies the averages into the parameters, for good.
      #
      # @return [EMA] self
      def copy_to_params
        @params.zip(@averages).each { |p, avg| p.data = avg }
        self
      end

      # Runs the block with the averages in the parameters, then puts the
      # trained values back (even if the block raises): to evaluate, sample
      # from or save the averaged model while training goes on.
      #
      # @yieldreturn [void]
      # @return [void]
      def swap
        trained = @params.map(&:data)
        copy_to_params
        yield
      ensure
        @params.zip(trained).each { |p, data| p.data = data } if trained
      end
    end
  end
end
