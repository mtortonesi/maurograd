module Maurograd
  module IR
    # Elementwise core ops.
    #
    # Unary math: neg and abs take any dtype; the others need floats.
    # Their result has the operand's type.
    {
      neg: :any, abs: :any,
      exp: :float, log: :float, log1p: :float, sqrt: :float, tanh: :float,
      logistic: :float # 1 / (1 + e^-x), the sigmoid
    }.each do |name, constraint|
      define_op name do
        operands :x
        traits :elementwise
        dtypes constraint
        infer { |x| x }
      end
    end

    # x ** exponent, with a constant exponent.
    define_op :pow do
      operands :x
      attribute :exponent, :numeric
      traits :elementwise
      dtypes :float
      infer { |x, **| x }
    end

    # Binary arithmetic: operands share a dtype and broadcast (Type.broadcast).
    {add: true, sub: false, mul: true, div: false, maximum: true, minimum: true}.each do |name, commutative|
      define_op name do
        operands :lhs, :rhs
        traits :elementwise, :broadcasting
        traits :commutative if commutative
        dtypes :float if name == :div
        infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      end
    end

    # Comparisons: 1 where lhs > rhs (or >=), 0 elsewhere, in the operands'
    # dtype. They broadcast, and have no gradient.
    %i[greater greater_equal].each do |name|
      define_op name do
        operands :lhs, :rhs
        traits :elementwise, :broadcasting, :non_differentiable
        infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      end
    end
  end
end
