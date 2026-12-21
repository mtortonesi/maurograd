module Maurograd
  module IR
    # Elementwise core ops, with their gradient (VJP) rules. A rule gets an
    # op emitter, the gradient g of the result, the operands (and the
    # result, for `uses: :output`), and returns one gradient per operand.

    # Unary math: neg and abs take any dtype; the others need floats.
    # Their result has the operand's type.
    {
      neg: [:any, nil, ->(b, g, _x) { [b.neg(g)] }],
      abs: [:any, nil, ->(b, g, x) { [b.mul(g, IR.sign(b, x))] }],
      exp: [:float, :output, ->(b, g, _x, y) { [b.mul(g, y)] }],
      log: [:float, nil, ->(b, g, x) { [b.div(g, x)] }],
      log1p: [:float, nil, ->(b, g, x) { [b.div(g, b.add(x, IR.scalar(b, 1, x)))] }],
      sqrt: [:float, :output, ->(b, g, _x, y) { [b.div(g, b.mul(y, IR.scalar(b, 2, y)))] }],
      tanh: [:float, :output, ->(b, g, _x, y) { [b.tanh_grad(g, y)] }],
      # x in radians.
      sin: [:float, nil, ->(b, g, x) { [b.mul(g, b.cos(x))] }],
      cos: [:float, nil, ->(b, g, x) { [b.neg(b.mul(g, b.sin(x)))] }],
      # 1 / (1 + e^-x), the sigmoid.
      logistic: [:float, :output, ->(b, g, _x, y) { [b.logistic_grad(g, y)] }]
    }.each do |name, (constraint, uses, rule)|
      define_op name do
        operands :x
        traits :elementwise
        dtypes constraint
        infer { |x| x }
        vjp(uses: uses, &rule)
      end
    end

    # x ** exponent, with a constant exponent.
    define_op :pow do
      operands :x
      attribute :exponent, :numeric
      traits :elementwise
      dtypes :float
      infer { |x, **| x }
      vjp do |b, g, x, exponent:|
        [b.mul(g, b.mul(b.pow(x, exponent: exponent - 1), IR.scalar(b, exponent, x)))]
      end
    end

    # Binary arithmetic: operands share a dtype and broadcast (Type.broadcast).
    # Each gradient is summed back to its operand's shape (IR.sum_to), and
    # computed only if needed (constants, x * 0.5, need none).
    define_op :add do
      operands :lhs, :rhs
      traits :elementwise, :broadcasting, :commutative
      infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      vjp { |b, g, lhs, rhs| [-> { IR.sum_to(b, g, lhs.shape) }, -> { IR.sum_to(b, g, rhs.shape) }] }
    end

    define_op :sub do
      operands :lhs, :rhs
      traits :elementwise, :broadcasting
      infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      vjp { |b, g, lhs, rhs| [-> { IR.sum_to(b, g, lhs.shape) }, -> { IR.sum_to(b, b.neg(g), rhs.shape) }] }
    end

    define_op :mul do
      operands :lhs, :rhs
      traits :elementwise, :broadcasting, :commutative
      infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      vjp { |b, g, lhs, rhs| [-> { IR.sum_to(b, b.mul(g, rhs), lhs.shape) }, -> { IR.sum_to(b, b.mul(g, lhs), rhs.shape) }] }
    end

    # d(l/r)/dr = -(l/r)/r: the result y saves a product.
    define_op :div do
      operands :lhs, :rhs
      traits :elementwise, :broadcasting
      dtypes :float
      infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
      vjp(uses: :output) do |b, g, lhs, rhs, y|
        g_lhs = nil
        g_over_rhs = -> { g_lhs ||= b.div(g, rhs) }
        [-> { IR.sum_to(b, g_over_rhs.call, lhs.shape) }, -> { IR.sum_to(b, b.neg(b.mul(g_over_rhs.call, y)), rhs.shape) }]
      end
    end

    # The gradient goes to the operand that wins; on ties, to rhs (so
    # relu = maximum(x, 0) has gradient 0 at 0, as ReLU had).
    {maximum: :lhs, minimum: :rhs}.each do |name, larger|
      define_op name do
        operands :lhs, :rhs
        traits :elementwise, :broadcasting, :commutative
        infer { |lhs, rhs| Type.broadcast(lhs, rhs) }
        vjp do |b, g, lhs, rhs|
          mask = nil
          lhs_wins = -> { mask ||= (larger == :lhs) ? b.greater(lhs, rhs) : b.greater(rhs, lhs) }
          [-> { IR.sum_to(b, b.mul(g, lhs_wins.call), lhs.shape) },
            -> { IR.sum_to(b, b.mul(g, b.sub(IR.scalar(b, 1, lhs_wins.call), lhs_wins.call)), rhs.shape) }]
        end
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
