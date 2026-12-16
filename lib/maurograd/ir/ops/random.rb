module Maurograd
  module IR
    # Random floating-point arrays, drawn from the backend's generator
    # (Maurograd.seed! seeds it). Never folded, deduplicated or reordered.

    # random_normal: N(0, 1); random_uniform: U[0, 1).
    %i[random_normal random_uniform].each do |name|
      define_op name do
        attribute :shape, :shape
        attribute :dtype, :dtype, default: :f32
        traits :rng, :non_differentiable
        infer do |shape:, dtype:|
          type = Type.new(shape: shape, dtype: dtype)
          raise ArgumentError, "needs a floating-point dtype, got #{dtype}" unless type.float?

          type
        end
      end
    end

    # 1 with probability p, 0 otherwise.
    define_op :random_bernoulli do
      attribute :shape, :shape
      attribute :p, :numeric
      attribute :dtype, :dtype, default: :f32
      traits :rng, :non_differentiable
      infer do |shape:, p:, dtype:|
        type = Type.new(shape: shape, dtype: dtype)
        raise ArgumentError, "needs a floating-point dtype, got #{dtype}" unless type.float?
        raise ArgumentError, "p must be in [0, 1], got #{p}" unless p.between?(0, 1)

        type
      end
    end
  end
end
