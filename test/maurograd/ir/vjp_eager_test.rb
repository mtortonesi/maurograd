require "ir_kernel_check"

# Every gradient rule with an eager counterpart, against today's
# Tensor#backward on the same backend: the IR's gradients (IR.vjp through
# the interpreter) for a random cotangent, against the eager engine's for
# the same upstream gradient. CPU and MLX, f32.
describe "IR gradient rules against the eager engine" do
  include IRKernelCheck

  bn_stats = Struct.new(:running_mean, :running_var)
  normal = ->(*shapes) { shapes.map { |s| [s, :normal] } }

  # [op, [[shape, kind], ...], attrs, eager f(*tensors)]
  cases = [
    [:add, normal.call([2, 3], [3]), {}, ->(x, y) { x + y }],
    [:sub, normal.call([2, 1, 4], [3, 1]), {}, ->(x, y) { x - y }],
    [:mul, normal.call([2, 3], [2, 1]), {}, ->(x, y) { x * y }],
    [:div, [[[2, 3], :normal], [[3], :away]], {}, ->(x, y) { x / y }],
    [:neg, normal.call([2, 3]), {}, ->(x) { -x }],
    [:pow, [[[2, 3], :positive]], {exponent: -1.5}, ->(x) { x**-1.5 }],
    [:exp, normal.call([2, 3]), {}, ->(x) { x.exp }],
    [:log, [[[2, 3], :positive]], {}, ->(x) { x.log }],
    [:tanh, normal.call([2, 3]), {}, ->(x) { x.tanh }],
    [:logistic, normal.call([2, 3]), {}, ->(x) { x.sigmoid }],
    [:reduce_sum, normal.call([2, 3, 4]), {axes: [0, 2], keepdims: true}, ->(x) { x.sum(axis: [0, 2], keepdims: true) }],
    [:reduce_sum, normal.call([2, 3, 4]), {}, ->(x) { x.sum }],
    [:logsumexp, normal.call([2, 3, 4]), {axes: 1}, ->(x) { x.logsumexp(axis: 1) }],
    [:log_softmax, normal.call([3, 5]), {}, ->(x) { x.log_softmax }],
    [:relu, normal.call([3, 5]), {}, ->(x) { x.relu }],
    [:reshape, normal.call([2, 3, 4]), {shape: [6, 4]}, ->(x) { x.reshape(6, 4) }],
    [:transpose, normal.call([2, 3, 4]), {perm: [2, 0, 1]}, ->(x) { x.permute(2, 0, 1) }],
    [:slice, normal.call([2, 5, 3]), {axis: 1, start: 1, stop: 4}, ->(x) { x.slice(1, 1...4) }],
    [:concat, normal.call([2, 1, 3], [2, 2, 3]), {axis: 1}, ->(*xs) { Maurograd.concat(xs, axis: 1) }],
    [:matmul, normal.call([3, 4], [4, 2]), {}, ->(a, b) { a.matmul(b) }],
    [:solve, [[[3, 3], :dominant], [[3, 2], :normal]], {}, ->(a, b) { a.solve(b) }],
    [:solve, [[[3, 3], :dominant], [[3], :normal]], {}, ->(a, b) { a.solve(b) }],
    [:logdet, [[[3, 3], :dominant]], {}, ->(a) { a.logdet }],
    [:conv2d, normal.call([2, 3, 7, 8], [4, 3, 3, 3]), {stride: 2, padding: 1}, ->(x, w) { Maurograd::Ops::Conv2D.apply(x, w, nil, 2, 1) }],
    [:conv2d, normal.call([2, 3, 6, 6], [4, 3, 3, 3]), {}, ->(x, w) { x.conv2d(w) }],
    [:conv_transpose2d, normal.call([2, 4, 3, 3], [4, 2, 3, 3]), {stride: 2, padding: 1, output_padding: 1},
      ->(x, w) { x.conv_transpose2d(w, stride: 2, padding: 1, output_padding: 1) }],
    [:maxpool2d, normal.call([2, 3, 6, 6]), {kernel: [2, 2], stride: 2}, ->(x) { x.maxpool2d(2, stride: 2) }],
    [:maxpool2d, normal.call([2, 3, 7, 7]), {kernel: [3, 3], stride: 2, padding: 1}, ->(x) { x.maxpool2d(3, stride: 2, padding: 1) }],
    [:batchnorm2d, normal.call([2, 3, 4, 4], [3], [3]), {eps: 1e-3},
      lambda do |x, gamma, beta|
        stats = bn_stats.new(x.backend.zeros([3]), x.backend.ones([3]))
        Maurograd::Ops::BatchNorm2D.apply(x, gamma, beta, stats: stats, training: true, eps: 1e-3)
      end],
    [:group_norm, normal.call([2, 4, 3, 3], [4], [4]), {groups: 2, eps: 1e-3},
      ->(x, gamma, beta) { Maurograd::Ops::GroupNorm.apply(x, gamma, beta, groups: 2, eps: 1e-3) }]
  ]

  %i[cpu mlx].each do |backend|
    cases.each_with_index do |(name, inputs, attrs, eager), i|
      it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{backend}".squeeze(" ") do
        skip_unless_backend(backend)
        bk = Maurograd::Backends.fetch(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f32, (100 * i) + j) }
        f = ir_function(name, arrays, attrs)
        cotangent = ir_input(f.returns.first.shape, :normal, :f32, (100 * i) + 99)
        grads = Maurograd::IR::Interpreter.run(Maurograd::IR.vjp(f), (arrays + [cotangent]).map { |a| bk.from(a) }, backend: backend)

        tensors = arrays.map { |a| Maurograd::Tensor.new(a, requires_grad: true, backend: backend) }
        eager.call(*tensors).backward(bk.from(cotangent))
        tensors.zip(grads).each do |t, g|
          expect(rel_err(bk.to_numo(g), bk.to_numo(t.grad))).to be <= 1e-4
        end
      end
    end
  end
end
