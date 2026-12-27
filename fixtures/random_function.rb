# Random IR functions, for testing fusion: against plain plans, on the CPU
# and on the GPU.
module RandomFunction
  # A random function of elementwise ops over [4, 4] (and [4], [] and
  # [1, 4] values), with reductions, views and constants among them.
  def random_function(rng, dtype)
    type = ->(*shape) { Maurograd::IR::Type.new(shape: shape, dtype: dtype) }
    unary = %i[neg abs exp log log1p sqrt tanh logistic sin cos relu]
    binary = %i[add sub mul div maximum minimum greater greater_equal relu_grad tanh_grad logistic_grad]
    Maurograd::IR::Builder.function(:random, x: type.call(4, 4), y: type.call(4, 4), b: type.call(4)) do |bd, x, y, b|
      pool = [x, y, b]
      pick = ->(shape = nil) { (shape ? pool.select { |v| v.shape == shape } : pool).sample(random: rng) }
      14.times do
        v = case rng.rand(10)
        when 0, 1, 2 then (rng.rand(5) == 0) ? bd.pow(pick.call, exponent: [2, 0.5, 3, -1].sample(random: rng)) : bd.emit(unary.sample(random: rng), pick.call)
        when 3, 4, 5
          op = binary.sample(random: rng)
          a = pick.call
          bd.emit(op, a, op.end_with?("_grad") ? pick.call(a.shape) : pick.call)
        when 6 then bd.emit(binary.first(8).sample(random: rng), pick.call, bd.constant(value: rng.rand(-2.0..2.0).round(2), dtype: dtype))
        when 7 then bd.emit(%i[reduce_sum reduce_max].sample(random: rng), pick.call([4, 4]), axes: [[0], [1], [0, 1]].sample(random: rng), keepdims: rng.rand(2) == 0)
        when 8 then (rng.rand(2) == 0) ? bd.transpose(pick.call([4, 4]), perm: [1, 0]) : bd.reshape(bd.reshape(pick.call([4, 4]), shape: [16]), shape: [4, 4])
        else bd.broadcast_to(pick.call([4]), shape: [4, 4])
        end
        pool << v
      end
      [pool.last, pool[-4], pool[-8]].uniq
    end
  end

  # Values to run them on: from -3 to 3, some special (NaNs, infinities,
  # zeros of both signs, values that underflow or overflow).
  def random_values(rng, count)
    special = [0.0, -0.0, 1.0, -1.0, Float::NAN, Float::INFINITY, -Float::INFINITY, 1e-40, 3e38, 88.7, -104.0]
    Array.new(count) { (rng.rand(4) == 0) ? special.sample(random: rng) : rng.rand(-3.0..3.0) }
  end
end
