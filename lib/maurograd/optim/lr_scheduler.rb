module Maurograd
  module Optim
    # Learning-rate schedules: each sets its optimizer's lr from a step
    # count, starting from the lr the optimizer had when the schedule was
    # created (base_lr). Call #step once per optimizer step (or once per
    # epoch, if the schedule is counted in epochs):
    #
    #   optimizer = Optim::Adam.new(model.parameters, lr: 2e-4)
    #   schedule = Optim::CosineAnnealingLR.new(optimizer, t_max: 20_000, warmup: 500)
    #   loop { ...; optimizer.step; schedule.step }
    #
    # As in PyTorch, creating a schedule already sets the lr for step 0.
    class LRScheduler
      attr_reader :optimizer, :base_lr, :step_count

      def initialize(optimizer)
        @optimizer = optimizer
        @base_lr = optimizer.lr
        @step_count = 0
        @optimizer.lr = lr
      end

      # The lr at the current step.
      def lr = lr_at(@step_count)

      # Advances one step and updates the optimizer's lr.
      def step
        @step_count += 1
        @optimizer.lr = lr
      end

      # The lr at step t.
      def lr_at(t)
        raise NotImplementedError, "#{self.class} must implement #lr_at"
      end
    end

    # base_lr times a factor computed by a block from the step:
    #
    #   LambdaLR.new(optimizer) { |t| 0.95**t }
    class LambdaLR < LRScheduler
      def initialize(optimizer, &factor)
        raise ArgumentError, "LambdaLR needs a block" unless factor

        @factor = factor
        super(optimizer)
      end

      def lr_at(t) = @base_lr * @factor.call(t)
    end

    # base_lr, multiplied by gamma every step_size steps.
    class StepLR < LRScheduler
      def initialize(optimizer, step_size:, gamma: 0.1)
        @step_size = step_size
        @gamma = gamma
        super(optimizer)
      end

      def lr_at(t) = @base_lr * (@gamma**(t / @step_size))
    end

    # Cosine annealing (Loshchilov and Hutter, 2017) from base_lr down to
    # eta_min over t_max steps, staying at eta_min afterwards:
    #
    #   lr = eta_min + (base_lr - eta_min) * (1 + cos(pi * t / t_max)) / 2
    #
    # With warmup: w, the lr first rises linearly from base_lr / w to
    # base_lr over w steps, and the cosine runs over the remaining
    # t_max - w steps.
    class CosineAnnealingLR < LRScheduler
      def initialize(optimizer, t_max:, eta_min: 0.0, warmup: 0)
        raise ArgumentError, "warmup (#{warmup}) must be less than t_max (#{t_max})" unless warmup < t_max

        @t_max = t_max
        @eta_min = eta_min
        @warmup = warmup
        super(optimizer)
      end

      def lr_at(t)
        return @base_lr * (t + 1) / @warmup if t < @warmup

        progress = [(t - @warmup).to_f / (@t_max - @warmup), 1.0].min
        @eta_min + ((@base_lr - @eta_min) * (1 + Math.cos(Math::PI * progress)) / 2)
      end
    end
  end
end
