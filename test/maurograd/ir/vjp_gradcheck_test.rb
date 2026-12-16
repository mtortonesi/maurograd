require "ir_gradcheck"

# Every gradient rule, checked against finite differences of its op: the
# rules run through IR.vjp and the interpreter, on the CPU. f64 where the
# CPU kernels allow it (f64 normalizations run their decompositions); f32
# for convolution and pooling, whose C kernels are f32 only.
describe "IR gradient rules against finite differences" do
  include IRGradCheck

  normal = ->(*shapes) { shapes.map { |s| [s, :normal] } }
  binary_shapes = [[[2, 3], [2, 3]], [[2, 3], [3]], [[2, 1, 4], [3, 1]], [[], [4]]]

  # [op, [[shape, kind], ...], attrs, dtype]
  cases = [
    [:neg, normal.call([2, 3]), {}], [:abs, normal.call([2, 3]), {}], [:exp, normal.call([2, 3]), {}],
    [:log, [[[2, 3], :positive]], {}], [:log1p, [[[2, 3], :positive]], {}], [:sqrt, [[[2, 3], :positive]], {}],
    [:tanh, normal.call([2, 3]), {}], [:logistic, normal.call([2, 3]), {}], [:tanh, normal.call([]), {}]
  ]
  [2, 3, 0.5, -1.5].each { |e| cases << [:pow, [[[2, 3], :positive]], {exponent: e}] }
  binary_shapes.each do |shapes|
    %i[add sub mul maximum minimum].each { |name| cases << [name, normal.call(*shapes), {}] }
    cases << [:div, [[shapes[0], :normal], [shapes[1], :away]], {}]
  end
  [{}, {axes: 1}, {axes: [0, 2], keepdims: true}, {axes: -1, keepdims: false}].each do |attrs|
    cases << [:reduce_sum, normal.call([2, 3, 4]), attrs]
    cases << [:reduce_max, normal.call([2, 3, 4]), attrs]
    cases << [:logsumexp, normal.call([2, 3, 4]), attrs]
  end
  cases.concat([
    [:reshape, normal.call([2, 3, 4]), {shape: [4, 6]}],
    [:transpose, normal.call([2, 3, 4]), {perm: [2, 0, 1]}],
    [:broadcast_to, normal.call([3, 1]), {shape: [2, 3, 4]}],
    [:slice, normal.call([2, 5, 3]), {axis: 1, start: 1, stop: 4}],
    [:pad, normal.call([2, 3]), {axis: 0, before: 1, after: 2}],
    [:concat, normal.call([2, 1, 3], [2, 2, 3], [2, 1, 3]), {axis: 1}],
    [:matmul, normal.call([3, 4], [4, 2]), {}],
    [:solve, [[[3, 3], :dominant], [[3], :normal]], {}],
    [:solve, [[[3, 3], :dominant], [[3, 2], :normal]], {}],
    [:inv, [[[3, 3], :dominant]], {}],
    [:logdet, [[[3, 3], :dominant]], {}],
    [:relu, normal.call([3, 4]), {}],
    [:log_softmax, normal.call([3, 4]), {}],
    [:log_softmax, normal.call([3, 4, 2]), {axis: 1}],
    [:batchnorm2d, normal.call([2, 3, 2, 3], [3], [3]), {}],
    [:group_norm, normal.call([2, 4, 3], [4], [4]), {groups: 2}],
    # Second derivatives, through the decompositions.
    [:batchnorm2d_grad, normal.call([2, 3, 2, 2], [2, 3, 2, 2], [3]), {}],
    [:group_norm_grad, normal.call([2, 4, 3], [2, 4, 3], [4]), {groups: 2}],
    [:cast, normal.call([2, 3]), {dtype: :f64}, :f32],
    [:conv2d, normal.call([2, 2, 5, 5], [3, 2, 3, 3]), {}, :f32],
    [:conv2d, normal.call([1, 2, 7, 8], [3, 2, 3, 3]), {stride: 2, padding: 1}, :f32],
    [:conv_transpose2d, normal.call([1, 3, 3, 4], [3, 2, 3, 3]), {stride: 2, padding: 1, output_padding: [1, 0]}, :f32],
    [:conv2d_weight_grad, normal.call([1, 2, 5, 5], [1, 3, 3, 3]), {kernel: [3, 3]}, :f32],
    [:maxpool2d, normal.call([1, 2, 4, 4]), {kernel: [2, 2], stride: 2}, :f32],
    [:maxpool2d, normal.call([1, 2, 5, 5]), {kernel: [3, 3], stride: 2, padding: 1}, :f32]
  ])

  cases.each_with_index do |(name, inputs, attrs, dtype), i|
    dtype ||= :f64
    it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} (#{dtype})".squeeze(" ") do
      arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dtype, (100 * i) + j) }
      ir_gradcheck(ir_function(name, arrays, attrs), arrays)
    end
  end

  it "differentiates a function that uses values several times" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(3, 4), w: ir.f64(4, 2), b: ir.f64(2)) do |bld, x, w, bias|
      h = bld.tanh(bld.add(bld.matmul(x, w), bias))
      bld.reduce_sum(bld.mul(bld.log_softmax(h), h), axes: 1)
    end
    ir_gradcheck(f, [ir_input([3, 4], :normal, :f64, 1), ir_input([4, 2], :normal, :f64, 2), ir_input([2], :normal, :f64, 3)])
  end

  it "differentiates its own gradients (second derivatives)" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(3), w: ir.f64(3)) do |bld, x, w|
      bld.reduce_sum(bld.mul(bld.logistic(bld.mul(x, w)), bld.exp(x)))
    end
    df = ir.vjp(f)
    inputs = [ir_input([3], :normal, :f64, 1), ir_input([3], :normal, :f64, 2), Numo::DFloat.cast(1.0)]
    ir_gradcheck(df, inputs)
  end

  it "gives zeros to parameters no gradient reaches, and none through integers" do
    ir = Maurograd::IR
    f = ir::Builder.function(:f, x: ir.f64(2), unused: ir.f64(3), i: ir.i32(2)) do |bld, x, _unused, i|
      bld.mul(x, bld.cast(i, dtype: :f64))
    end
    dx, dunused, di = ir::Interpreter.run(ir.vjp(f), [Numo::DFloat[1, 2], Numo::DFloat[1, 2, 3], Numo::Int32[3, 4], Numo::DFloat[1, 1]], backend: :cpu)
    expect(dx).to be == Numo::DFloat[3, 4]
    expect(dunused).to be == Numo::DFloat.zeros(3)
    expect(di).to be == Numo::Int32.zeros(2)
  end
end
