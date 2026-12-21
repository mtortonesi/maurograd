# Differential tests: every IR op, run by the interpreter through a
# backend's kernel table, against today's eager engine on the same backend
# (Tensor methods where there is one, else the backend method the eager
# ops call). CPU and Ruby in f32 and f64; MLX in f32, where it can be
# loaded.
require "ir_kernel_check"

describe "IR kernels against the eager engine" do
  include IRKernelCheck

  configs = {"cpu f32" => [:cpu, :f32, 1e-5], "cpu f64" => [:cpu, :f64, 1e-12], "ruby f32" => [:ruby, :f32, 1e-5], "ruby f64" => [:ruby, :f64, 1e-12], "mlx f32" => [:mlx, :f32, 1e-5]}

  tensor = ->(f) { ->(_bk, *ts) { f.call(*ts) } }
  native = ->(f) { ->(bk, *ts) { f.call(bk, *ts.map(&:data)) } }
  binary_shapes = [[[2, 3], [2, 3]], [[2, 3], [3]], [[2, 1, 4], [3, 1]], [[], [4]]]

  cases = [
    [:neg, [[2, 3]], :normal, {}, tensor.call(->(x) { -x })],
    [:abs, [[2, 3]], :normal, {}, native.call(->(bk, x) { bk.abs(x) })],
    [:exp, [[2, 3]], :normal, {}, tensor.call(->(x) { x.exp })],
    [:log, [[2, 3]], :positive, {}, tensor.call(->(x) { x.log })],
    [:log1p, [[2, 3]], :positive, {}, native.call(->(bk, x) { bk.log1p(x) })],
    [:sqrt, [[2, 3]], :positive, {}, native.call(->(bk, x) { bk.sqrt(x) })],
    [:sin, [[2, 3]], :normal, {}, native.call(->(bk, x) { bk.sin(x) })],
    [:cos, [[2, 3]], :normal, {}, native.call(->(bk, x) { bk.cos(x) })],
    [:tanh, [[2, 3]], :normal, {}, tensor.call(->(x) { x.tanh })],
    [:logistic, [[2, 3]], :normal, {}, tensor.call(->(x) { x.sigmoid })],
    [:tanh, [[]], :normal, {}, tensor.call(->(x) { x.tanh })]
  ]
  [2, 3, 0.5, -1.5].each do |e|
    cases << [:pow, [[2, 3]], :positive, {exponent: e}, tensor.call(->(x) { x**e })]
  end
  binary_shapes.each do |shapes|
    cases << [:add, shapes, :normal, {}, tensor.call(->(x, y) { x + y })]
    cases << [:sub, shapes, :normal, {}, tensor.call(->(x, y) { x - y })]
    cases << [:mul, shapes, :normal, {}, tensor.call(->(x, y) { x * y })]
    cases << [:div, shapes, :away, {}, tensor.call(->(x, y) { x / y })]
    %i[maximum minimum greater greater_equal].each do |name|
      cases << [name, shapes, :normal, {}, native.call(->(bk, x, y) { bk.public_send(name, x, y) })]
    end
  end
  [[nil, false], [nil, true], [0, false], [-1, true], [[0, 2], false], [[2, 0], true]].each do |axes, keepdims|
    cases << [:reduce_sum, [[2, 3, 4]], :normal, {axes: axes, keepdims: keepdims}, tensor.call(->(x) { x.sum(axis: axes, keepdims: keepdims) })]
  end
  [[[0, 1, 2], false], [[1], false], [[2], true], [[0, 2], true]].each do |axes, keepdims|
    cases << [:reduce_max, [[2, 3, 4]], :normal, {axes: axes, keepdims: keepdims},
      native.call(->(bk, x) { bk.max(x, axis: axes, keepdims: keepdims) })]
  end

  configs.each do |config, (backend, dtype, tol)|
    cases.each_with_index do |(name, shapes, kind, attrs, reference), i|
      it "#{name} #{shapes.inspect} #{attrs.inspect unless attrs.empty?} on #{config}".squeeze(" ") do
        skip_unless_backend(backend)
        inputs = shapes.each_with_index.map { |shape, j| ir_input(shape, kind, dtype, (100 * i) + j) }
        bk = Maurograd::Backends.fetch(backend)
        want = reference.call(bk, *inputs.map { |a| Maurograd::Tensor.new(a, backend: backend) })
        expect(rel_err(run_ir(backend, name, inputs, attrs), want)).to be <= tol
      end
    end
  end

  it "keeps i32 arithmetic and reductions in i32 on the CPU" do
    i32 = ->(values) { Maurograd::CPU.array(values, :i32) }
    a = i32.call([[1, -2, 3], [-4, 5, -6]])
    b = i32.call([2, 2, -7])
    {
      [:neg, [a], {}] => [[-1, 2, -3], [4, -5, 6]],
      [:abs, [a], {}] => [[1, 2, 3], [4, 5, 6]],
      [:add, [a, b], {}] => [[3, 0, -4], [-2, 7, -13]],
      [:sub, [a, b], {}] => [[-1, -4, 10], [-6, 3, 1]],
      [:mul, [a, b], {}] => [[2, -4, -21], [-8, 10, 42]],
      [:maximum, [a, b], {}] => [[2, 2, 3], [2, 5, -6]],
      [:minimum, [a, b], {}] => [[1, -2, -7], [-4, 2, -7]],
      [:greater, [a, b], {}] => [[0, 0, 1], [0, 1, 1]],
      [:greater_equal, [a, b], {}] => [[0, 0, 1], [0, 1, 1]],
      [:reduce_sum, [a], {axes: 1}] => [2, -5],
      [:reduce_sum, [a], {}] => -3,
      [:reduce_max, [a], {axes: 0, keepdims: true}] => [[1, 5, 3]]
    }.each do |(name, inputs, attrs), want|
      got = run_ir(:cpu, name, inputs, attrs)
      expect(got).to be == i32.call(want)
    end
  end

  it "reduces over no axes as the identity" do
    x = ir_input([2, 3], :normal, :f32, 1)
    expect(run_ir(:cpu, :reduce_sum, [x], {axes: []})).to be == x
    expect(run_ir(:cpu, :reduce_max, [x], {axes: [], keepdims: true})).to be == x
  end

  it "keeps i32 in i32 on MLX" do
    skip_unless_backend(:mlx)
    i32 = ->(values) { Maurograd::CPU.array(values, :i32) }
    a = i32.call([[1, -2, 3], [-4, 5, -6]])
    b = i32.call([2, 2, -7])
    expect(run_ir(:mlx, :add, [a, b])).to be == i32.call([[3, 0, -4], [-2, 7, -13]])
    expect(run_ir(:mlx, :reduce_sum, [a], {axes: 0})).to be == i32.call([-3, 3, -3])
    expect(run_ir(:mlx, :maximum, [a, b])).to be == i32.call([[2, 2, 3], [2, 5, -6]])
    expect(run_ir(:mlx, :greater, [a, b])).to be == i32.call([[0, 0, 1], [0, 1, 1]])
    expect(run_ir(:mlx, :greater_equal, [a, b])).to be == i32.call([[0, 0, 1], [0, 1, 1]])
  end
end
