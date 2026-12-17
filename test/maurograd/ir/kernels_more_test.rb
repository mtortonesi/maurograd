require "ir_kernel_check"

# Differential tests for the shape, linear algebra, convolution, pooling and
# creation ops: each op through the interpreter, against today's eager
# engine on the same backend. CPU in f32 and f64 (the C convolution and
# pooling kernels are f32 only), MLX in f32. Random ops are in
# kernels_random_test.rb.
describe "IR kernels for shape, linear algebra, convolution and creation ops" do
  include IRKernelCheck

  configs = {"cpu f32" => [:cpu, :f32, 1e-5], "cpu f64" => [:cpu, :f64, 1e-12], "mlx f32" => [:mlx, :f32, 1e-4]}

  tensor = ->(f) { ->(_bk, *ts) { f.call(*ts) } }
  native = ->(f) { ->(bk, *ts) { f.call(bk, *ts.map(&:data)) } }
  # The input gradient of an eager computation f(x, *others), for the
  # upstream gradient g (always the last input).
  input_grad = lambda do |f|
    lambda do |_bk, x, *others, g|
      x = Maurograd::Tensor.new(x.data, requires_grad: true, backend: x.backend)
      f.call(x, *others).backward(g.data)
      x.grad
    end
  end

  # [op, [[shape, kind], ...], attrs, reference, f32_only]
  cases = [
    [:reshape, [[[2, 3, 4], :normal]], {shape: [6, 4]}, tensor.call(->(x) { x.reshape(6, 4) })],
    [:reshape, [[[1, 1], :normal]], {shape: []}, ->(bk, x) { Numo::DFloat.cast(bk.to_numo(x.data).flatten[0]) }],
    [:transpose, [[[2, 3, 4], :normal]], {perm: [2, 0, 1]}, tensor.call(->(x) { x.permute(2, 0, 1) })],
    [:broadcast_to, [[[3, 1], :normal]], {shape: [2, 3, 4]}, native.call(->(bk, x) { x * bk.ones([2, 3, 4]) })],
    [:broadcast_to, [[[], :normal]], {shape: [2, 2]}, native.call(->(bk, x) { x * bk.ones([2, 2]) })],
    [:slice, [[[2, 5, 3], :normal]], {axis: 1, start: 1, stop: 4}, tensor.call(->(x) { x.slice(1, 1...4) })],
    [:slice, [[[4, 3], :normal]], {axis: -2, start: 0, stop: 1}, tensor.call(->(x) { x.slice(0, 0...1) })],
    [:pad, [[[2, 3], :normal]], {axis: 1, before: 2, after: 1}, native.call(->(bk, x) { bk.pad(x, 1, 2, 1) })],
    [:concat, [[[2, 1, 4], :normal], [[2, 3, 4], :normal], [[2, 2, 4], :normal]], {axis: 1},
      tensor.call(->(*xs) { Maurograd.concat(xs, axis: 1) })],
    [:concat, [[[3], :normal]], {axis: 0}, tensor.call(->(x) { Maurograd.concat([x], axis: 0) })],
    [:matmul, [[[3, 4], :normal], [[4, 5], :normal]], {}, tensor.call(->(a, b) { a.matmul(b) })],
    [:matmul, [[[3, 4], :normal], [[5, 4], :normal]], {transpose_b: true}, tensor.call(->(a, b) { a.matmul(b.transpose) })],
    [:matmul, [[[4, 3], :normal], [[4, 5], :normal]], {transpose_a: true}, tensor.call(->(a, b) { a.transpose.matmul(b) })],
    [:matmul, [[[4, 3], :normal], [[5, 4], :normal]], {transpose_a: true, transpose_b: true}, tensor.call(->(a, b) { a.transpose.matmul(b.transpose) })],
    [:solve, [[[4, 4], :dominant], [[4], :normal]], {}, tensor.call(->(a, b) { a.solve(b) })],
    [:solve, [[[4, 4], :dominant], [[4, 2], :normal]], {}, tensor.call(->(a, b) { a.solve(b) })],
    [:inv, [[[4, 4], :dominant]], {}, native.call(->(bk, a) { bk.inv(a) })],
    [:logdet, [[[4, 4], :dominant]], {}, tensor.call(->(a) { a.logdet })],
    [:conv2d, [[[2, 3, 7, 7], :normal], [[4, 3, 3, 3], :normal]], {},
      tensor.call(->(x, w) { x.conv2d(w) }), true],
    [:conv2d, [[[2, 3, 7, 7], :normal], [[4, 3, 3, 3], :normal]], {stride: 2, padding: 1},
      tensor.call(->(x, w) { Maurograd::Ops::Conv2D.apply(x, w, nil, 2, 1) }), true],
    [:conv_transpose2d, [[[2, 4, 4, 4], :normal], [[4, 3, 3, 3], :normal]], {stride: 2, padding: 1, output_padding: 1},
      tensor.call(->(x, w) { x.conv_transpose2d(w, stride: 2, padding: 1, output_padding: 1) }), true],
    [:conv2d_weight_grad, [[[2, 3, 7, 7], :normal], [[2, 4, 4, 4], :normal]], {kernel: [3, 3], stride: 2, padding: 1},
      lambda do |bk, x, g|
        w = Maurograd::Tensor.new(Numo::SFloat.new(4, 3, 3, 3).rand_norm, requires_grad: true, backend: bk.backend_name)
        Maurograd::Ops::Conv2D.apply(x, w, nil, 2, 1).backward(g.data)
        w.grad
      end, true],
    [:conv2d_weight_grad, [[[2, 2, 5, 6], :normal], [[2, 3, 3, 4], :normal]], {kernel: [3, 3]},
      lambda do |bk, x, g|
        w = Maurograd::Tensor.new(Numo::SFloat.new(3, 2, 3, 3).rand_norm, requires_grad: true, backend: bk.backend_name)
        x.conv2d(w).backward(g.data)
        w.grad
      end, true],
    [:maxpool2d, [[[2, 3, 6, 6], :normal]], {kernel: [2, 2], stride: 2},
      tensor.call(->(x) { x.maxpool2d(2, stride: 2) }), true],
    [:maxpool2d, [[[2, 3, 7, 7], :normal]], {kernel: [3, 3], stride: 2, padding: 1},
      tensor.call(->(x) { x.maxpool2d(3, stride: 2, padding: 1) }), true],
    [:maxpool2d, [[[1, 2, 5, 6], :normal]], {kernel: [2, 3], stride: 1},
      tensor.call(->(x) { x.maxpool2d([2, 3], stride: 1) }), true],
    [:maxpool2d_grad, [[[2, 3, 3, 3], :normal], [[2, 3, 6, 6], :normal]], {kernel: [2, 2], stride: 2},
      ->(bk, g, x) { input_grad.call(->(t) { t.maxpool2d(2, stride: 2) }).call(bk, x, g) }, true],
    [:maxpool2d_grad, [[[2, 3, 4, 4], :normal], [[2, 3, 7, 7], :normal]], {kernel: [3, 3], stride: 2, padding: 1},
      ->(bk, g, x) { input_grad.call(->(t) { t.maxpool2d(3, stride: 2, padding: 1) }).call(bk, x, g) }, true],
    [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4},
      native.call(->(bk, i) { bk.one_hot(i, 4) })],
    [:one_hot, [[[2, 3], [:indices, 5]]], {num_classes: 5},
      native.call(->(bk, i) { bk.reshape(bk.one_hot(bk.reshape(i, 6), 5), 2, 3, 5) })]
  ]

  configs.each do |config, (backend, dtype, tol)|
    cases.each_with_index do |(name, inputs, attrs, reference, f32_only), i|
      next if f32_only && dtype == :f64

      it "#{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} on #{config}".squeeze(" ") do
        skip_unless_backend(backend)
        arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dtype, (100 * i) + j) }
        attrs = attrs.merge(dtype: dtype) if name == :one_hot
        bk = Maurograd::Backends.fetch(backend)
        want = reference.call(bk, *arrays.map { |a| Maurograd::Tensor.new(a, backend: backend) })
        want = want.to_numo if want.is_a?(Maurograd::Tensor)
        want = bk.to_numo(want) if bk.native?(want)
        expect(rel_err(run_ir(backend, name, arrays, attrs), want)).to be <= tol
      end
    end
  end

  it "makes scalar constants of every dtype" do
    expect(run_ir(:cpu, :constant, [], value: 2.5)).to be == Numo::SFloat.cast(2.5)
    expect(run_ir(:cpu, :constant, [], value: 2.5, dtype: :f64)).to be == Numo::DFloat.cast(2.5)
    expect(run_ir(:cpu, :constant, [], value: -3, dtype: :i32)).to be == Numo::Int32.cast(-3)
    skip_unless_backend(:mlx)
    expect(run_ir(:mlx, :constant, [], value: 2.5)).to be == Numo::SFloat.cast(2.5)
    expect(run_ir(:mlx, :constant, [], value: 7, dtype: :i32)).to be == Numo::Int32.cast(7)
  end

  it "casts between dtypes, truncating floats to i32 toward zero" do
    x = Numo::SFloat[[-1.7, 0.5], [2.9, -0.2]]
    expect(run_ir(:cpu, :cast, [x], dtype: :i32)).to be == Numo::Int32[[-1, 0], [2, 0]]
    expect(run_ir(:cpu, :cast, [x], dtype: :f64)).to be == Numo::DFloat.cast(x)
    expect(run_ir(:cpu, :cast, [Numo::Int32[1, -2]], dtype: :f32)).to be == Numo::SFloat[1, -2]
    skip_unless_backend(:mlx)
    expect(run_ir(:mlx, :cast, [x], dtype: :i32)).to be == Numo::Int32[[-1, 0], [2, 0]]
    expect(run_ir(:mlx, :cast, [Numo::Int32[1, -2]], dtype: :f32)).to be == Numo::SFloat[1, -2]
    expect { run_ir(:mlx, :cast, [x], dtype: :f64) }.to raise_exception(NotImplementedError, message: be =~ /not f64/)
  end

  it "keeps i32 through shape ops" do
    a = Numo::Int32[[1, 2, 3], [4, 5, 6]]
    %i[cpu mlx].each do |backend|
      next if backend == :mlx && !IRKernelCheck.mlx?

      expect(run_ir(backend, :transpose, [a], perm: [1, 0])).to be == a.transpose
      expect(run_ir(backend, :broadcast_to, [Numo::Int32[[1], [2]]], shape: [2, 2, 3])).to be == Numo::Int32[[1, 1, 1], [2, 2, 2]] * Numo::Int32.ones(2, 1, 1)
      expect(run_ir(backend, :pad, [a], axis: 0, before: 1, after: 0)).to be == Numo::Int32[[0, 0, 0], [1, 2, 3], [4, 5, 6]]
      expect(run_ir(backend, :concat, [a, a], axis: 0)).to be == a.concatenate(a, axis: 0)
      expect(run_ir(backend, :slice, [a], axis: 1, start: 1, stop: 1).shape).to be == [2, 0]
      expect(run_ir(backend, :one_hot, [Numo::Int32[2, 0]], num_classes: 3, dtype: :i32)).to be == Numo::Int32[[0, 0, 1], [1, 0, 0]]
    end
  end

  it "rejects class indices out of range in one_hot" do
    expect { run_ir(:cpu, :one_hot, [Numo::Int32[0, 3]], num_classes: 3) }.to raise_exception(ArgumentError, message: be =~ /out of range/)
  end

  it "runs convolution and pooling in f32 only on the CPU" do
    x = ir_input([1, 1, 4, 4], :normal, :f64, 1)
    w = ir_input([1, 1, 3, 3], :normal, :f64, 2)
    expect { run_ir(:cpu, :conv2d, [x, w]) }.to raise_exception(NotImplementedError, message: be =~ /conv2d supports f32 only/)
    expect { run_ir(:cpu, :maxpool2d, [x], kernel: [2, 2], stride: 2) }.to raise_exception(NotImplementedError, message: be =~ /f32 only/)
  end
end
