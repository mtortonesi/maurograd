# Cross-backend tests: every op runs on the CPU backend (the reference) and
# on another backend from identical inputs, and forward outputs plus
# gradients must agree. Used by the MLX and Ruby backends' tests:
#
#   include_context CrossBackend, :mlx
#
# tolerance_scale multiplies every tolerance (the Ruby backend computes in
# double precision, so it is held to tighter ones); lenet_batch is the
# batch size of the LeNet training test.
CrossBackend = Sus::Shared("matches the CPU backend") do |backend, tolerance_scale: 1.0, lenet_batch: 16|
  define_method(:backend) { backend }
  define_method(:tolerance_scale) { tolerance_scale }
  define_method(:lenet_batch) { lenet_batch }

  # Largest absolute difference relative to the reference's magnitude,
  # between host arrays (CPU arrays: the tests need no Numo, so they run
  # on TruffleRuby too).
  def rel_err(got, want)
    expect(got.shape).to be == want.shape
    g, w = [got, want].map { |a| Maurograd::CPU.cast(a, :f64).to_binary.unpack("E*") }
    return 0.0 if w.empty?

    g.zip(w).map { |a, b| (a - b).abs }.max / [w.map(&:abs).max, 1e-6].max
  end

  # Runs `block` once per backend on tensors built from the same host
  # arrays. The block gets the input tensors and returns the output tensor;
  # we backprop a fixed random upstream gradient and collect, per backend,
  # [output, *input gradients] as host arrays.
  def on_both(*inputs, seed: 5)
    [:cpu, backend].map do |b|
      ts = inputs.map { |x| Maurograd::Tensor.new(x, requires_grad: true, backend: b) }
      out = yield(*ts)
      Maurograd.seed!(seed) # same upstream gradient for both backends
      dy = (out.size > 1) ? randn(*out.shape) : nil
      out.backward(dy)
      [out.to_host, *ts.map { |t| grad_of(t) }]
    end
  end

  # Gradient of a tensor as a host array.
  def grad_of(t)
    t.backend.to_host(t.grad)
  end

  # Each of other's arrays within tol (times the backend's tolerance
  # scale) of cpu's.
  def expect_match(cpu, other, tol: 1e-4)
    cpu.zip(other).each { |c, m| expect(rel_err(m, c)).to be < tol * tolerance_scale }
  end

  # Host arrays (f32): normal or uniform on [0, 1) from Maurograd's
  # generator, or given values.
  def randn(*shape) = Maurograd.randn(*shape, backend: :cpu).data

  def uniform(*shape) = Maurograd.rand(*shape, backend: :cpu).data

  def host_array(values, shape, dtype = :f32) = Maurograd::CPU.reshape(Maurograd::CPU.array(values, dtype), shape)

  it "refuses to mix CPU tensors with its own in one op" do
    a = Maurograd::Tensor.new([1.0], backend: :cpu)
    b = Maurograd::Tensor.new([1.0], backend: backend)
    expect { a + b }.to raise_exception(ArgumentError, message: be =~ /different backends/)
  end

  it "matches CPU on broadcasting arithmetic" do
    Maurograd.seed!(1)
    cpu, other = on_both(randn(2, 3, 4, 4), randn(1, 3, 1, 1)) { |a, b| ((a + b) * b - a)**2 }
    expect_match(cpu, other)
  end

  [[[2, 3], [3]], [[2, 3], [2, 1]], [[2, 1, 4], [3, 1]], [[2, 3], []]].each do |sa, sb|
    it "matches CPU on + - * / of #{sa} and #{sb}" do
      Maurograd.seed!(40)
      b = uniform(*sb) + 0.5 # away from 0, for the division
      cpu, other = on_both(randn(*sa), b) { |x, y| ((x + y) * (x - y)) + (x / y) - y }
      expect_match(cpu, other)
    end
  end

  it "matches CPU on negation and powers" do
    Maurograd.seed!(41)
    cpu, other = on_both(uniform(3, 4) + 0.5) do |x|
      -x + (x**3) + (x**0.5) + (x**-1.5)
    end
    expect_match(cpu, other)
  end

  it "matches CPU on matmul" do
    Maurograd.seed!(42)
    cpu, other = on_both(randn(4, 6), randn(6, 3)) { |a, b| a.matmul(b) }
    expect_match(cpu, other)
  end

  it "matches CPU on softmax and flatten" do
    Maurograd.seed!(43)
    cpu, other = on_both(randn(2, 3, 2, 2) * 3.0) { |x| x.softmax(axis: 1).flatten }
    expect_match(cpu, other, tol: 1e-5)
  end

  it "matches CPU on Linear" do
    Maurograd.seed!(2)
    cpu, other = on_both(randn(8, 5), randn(3, 5), randn(3)) { |x, w, b| x.linear(w, b) }
    expect_match(cpu, other)
  end

  [[1, 0], [1, 2], [2, 1]].each do |stride, padding|
    it "matches CPU on Conv2D (stride #{stride}, padding #{padding})" do
      Maurograd.seed!(3)
      cpu, other = on_both(randn(2, 3, 9, 9), randn(4, 3, 3, 3), randn(4)) do |x, w, b|
        x.conv2d(w, b, stride: stride, padding: padding)
      end
      expect_match(cpu, other)
    end
  end

  [[2, 2, 2, 0], [3, 3, 2, 0], [3, 2, 1, 1]].each do |kh, kw, stride, padding|
    it "matches CPU on MaxPool2D (#{kh}x#{kw}, stride #{stride}, padding #{padding})" do
      Maurograd.seed!(4)
      cpu, other = on_both(randn(2, 3, 8, 7)) { |x| x.maxpool2d([kh, kw], stride: stride, padding: padding) }
      expect_match(cpu, other)
    end
  end

  it "matches CPU on MaxPool2D ties: the gradient goes to the first maximum" do
    # Constant regions (as in MNIST backgrounds) make many windows tie.
    rng = Random.new(14)
    x = host_array(Array.new(64) { rng.rand(4).to_f }, [1, 1, 8, 8]) # values 0..3; N = C = 1 on purpose
    [[2, 2, 2, 0], [3, 3, 1, 1]].each do |kh, kw, stride, padding|
      Maurograd.seed!(14)
      cpu, other = on_both(x) { |t| t.maxpool2d([kh, kw], stride: stride, padding: padding) }
      expect_match(cpu, other)
    end
  end

  it "matches CPU on Permute and transpose" do
    Maurograd.seed!(15)
    cpu, other = on_both(randn(2, 3, 4, 5)) { |x| x.permute(0, 2, 3, 1).transpose(1, 3) }
    expect_match(cpu, other)
  end

  it "matches CPU on Reshape, including of a permuted input" do
    Maurograd.seed!(17)
    cpu, other = on_both(randn(2, 3, 4, 5)) { |x| x.permute(0, 2, 3, 1).reshape(-1, 15) }
    expect_match(cpu, other)
  end

  it "matches CPU on the elementwise functions" do
    Maurograd.seed!(20)
    cpu, other = on_both(randn(2, 3, 4, 5)) do |x|
      x.silu + (x.tanh * x.sigmoid) + (x * 0.5).exp + ((x * x) + 1.0).log - (x / 3)
    end
    expect_match(cpu, other)
  end

  it "matches CPU on sum and mean over axes" do
    Maurograd.seed!(21)
    cpu, other = on_both(randn(2, 3, 4, 5)) do |x|
      x.sum(axis: [1, 3]) + x.mean(axis: -1, keepdims: true).sum(axis: [1, 3]) + x.mean(axis: [2, 3]).sum(axis: 1, keepdims: true)
    end
    expect_match(cpu, other)
  end

  it "matches CPU on ReLU" do
    Maurograd.seed!(5)
    cpu, other = on_both(randn(4, 6)) { |x| x.relu }
    expect_match(cpu, other)
  end

  it "matches CPU on BatchNorm2D, including running statistics and eval mode" do
    Maurograd.seed!(6)
    x = randn(4, 3, 5, 5) * 2.0 + 1.0
    previous = Maurograd.backend
    layers = [:cpu, backend].map do |b|
      Maurograd.backend = b
      Maurograd::Layers::BatchNorm2D.new(3)
    ensure
      Maurograd.backend = previous
    end

    results = layers.map do |bn|
      bk = bn.gamma.backend.backend_name
      xt = Maurograd::Tensor.new(x, requires_grad: true, backend: bk)
      y = bn.forward(xt)
      # A random upstream gradient: an affine function of x (say 0.5*x - 1)
      # would make dx exactly zero, since BatchNorm's training-mode backward
      # projects out the mean and x_hat directions, leaving only rounding
      # noise to compare.
      Maurograd.seed!(16)
      y.backward(randn(*x.shape))
      train = [y.to_host, grad_of(xt), grad_of(bn.gamma), grad_of(bn.beta),
        bn.gamma.backend.to_host(bn.running_mean), bn.gamma.backend.to_host(bn.running_var)]

      bn.eval
      xe = Maurograd::Tensor.new(x, requires_grad: true, backend: bk)
      ye = bn.forward(xe)
      ye.backward(Maurograd::CPU.zeros(x.shape, :f32) + 1.0)
      train + [ye.to_host, grad_of(xe)]
    end

    expect_match(*results)
  end

  it "matches CPU on the losses" do
    Maurograd.seed!(7)
    logits = randn(6, 4)
    labels = host_array([0, 3, 1, 2, 3, 0], [6], :i32)
    soft = uniform(6, 4).then { |p| p / Maurograd::CPU.reduce_sum(p, [1], true) }
    probs = uniform(6, 4) * 0.9 + 0.05
    targets = uniform(6, 4)
    hard = host_array(targets.to_a.flatten.map { |v| v.round.to_f }, [6, 4])

    {
      "cross-entropy (indices)" => ->(b) { [Maurograd::Tensor.new(logits, requires_grad: true, backend: b), Maurograd::Tensor.new(labels, backend: b), Maurograd::Losses::CrossEntropyWithLogits] },
      "cross-entropy (soft)" => ->(b) { [Maurograd::Tensor.new(logits, requires_grad: true, backend: b), Maurograd::Tensor.new(soft, backend: b), Maurograd::Losses::CrossEntropyWithLogits] },
      "MSE" => ->(b) { [Maurograd::Tensor.new(probs, requires_grad: true, backend: b), Maurograd::Tensor.new(targets, backend: b), Maurograd::Losses::MSE] },
      "BCE" => ->(b) { [Maurograd::Tensor.new(probs, requires_grad: true, backend: b), Maurograd::Tensor.new(hard, backend: b), Maurograd::Losses::BCE] }
    }.each_value do |make|
      cpu, other = [:cpu, backend].map do |b|
        pred, target, loss_class = make.call(b)
        loss = loss_class.apply(pred, target)
        loss.backward
        [host_array([loss.item], [1]), grad_of(pred)]
      end
      expect_match(cpu, other)
    end
  end

  it "rejects out-of-range class indices" do
    logits = Maurograd::Tensor.new(Maurograd::CPU.zeros([2, 3], :f32), backend: backend)
    labels = Maurograd::Tensor.new(host_array([0, 3], [2], :i32), backend: backend)
    expect { Maurograd::Losses::CrossEntropyWithLogits.apply(logits, labels) }.to raise_exception(ArgumentError)
  end

  it "runs a tensor's operations on its new backend after Tensor#to" do
    x = Maurograd::Tensor.new([1.0, 2.0], backend: :cpu)
    expect((x + x).backend).to be(:equal?, Maurograd::Backends::CPU)
    x.to(backend)
    y = x + x
    expect(y.backend).to be(:equal?, Maurograd::Backends.fetch(backend))
    expect(y.to_host.to_a).to be == [2.0, 4.0]
  end

  it "moves a custom Module, nested BatchNorm2D statistics included, with Module#to" do
    Maurograd.seed!(18)
    x = randn(4, 3, 6, 6)
    block_class = Class.new(Maurograd::Layers::Module) do
      def initialize
        @convs = [Maurograd::Layers::Conv2D.new(3, 3, 3, padding: 1), Maurograd::Layers::Conv2D.new(3, 3, 3, padding: 1)]
        @bn = Maurograd::Layers::BatchNorm2D.new(3)
      end

      def forward(x)
        x + @convs[1].call(@bn.call(@convs[0].call(x)).relu)
      end
    end

    results = [:cpu, backend].map do |b|
      Maurograd.seed!(19) # same weights on both backends
      block = block_class.new.to(b)
      block.call(Maurograd::Tensor.new(x, backend: b)) # updates the running statistics
      bn = block.instance_variable_get(:@bn)
      expect(bn.running_mean.class).to be == Maurograd::Backends.fetch(b).from(host_array([0.0], [1])).class
      out = block.eval.call(Maurograd::Tensor.new(x, backend: b))
      [out.to_host, bn.gamma.backend.to_host(bn.running_var)]
    end

    expect_match(*results)
  end

  it "saves state and loads it on CPU, and the other way round" do
    Maurograd.seed!(22)
    x = randn(4, 2, 5, 5)
    build = lambda do |seed|
      Maurograd.seed!(seed)
      Maurograd::Layers::Sequential.new(Maurograd::Layers::Conv2D.new(2, 3, 3), Maurograd::Layers::BatchNorm2D.new(3)).to(:cpu)
    end

    on_other = build.call(23).to(backend)
    on_other.call(Maurograd::Tensor.new(x, backend: backend)) # running statistics move off their initial values
    on_cpu = build.call(24).load_state_dict(on_other.state_dict)
    expect(on_cpu.state_dict.keys).to be == on_other.state_dict.keys
    expect_match(on_cpu.state_dict.values, on_other.state_dict.values, tol: 1e-6)
    expect(on_cpu.layers[1].running_mean.class).to be == Maurograd::CPU::Array

    back = build.call(25).to(backend).load_state_dict(on_cpu.state_dict)
    expect_match([on_cpu.eval.call(Maurograd::Tensor.new(x, backend: :cpu)).to_host],
      [back.eval.call(Maurograd::Tensor.new(x, backend: backend)).to_host])
  end

  it "matches CPU for slice, chunk and concat" do
    Maurograd.seed!(26)
    cpu, other = on_both(randn(2, 6, 3), randn(2, 2, 3)) do |a, b|
      Maurograd.concat([a.slice(1, 1..4), b, a.chunk(2, axis: 1).last], axis: 1)
    end
    expect_match(cpu, other, tol: 1e-6)
  end

  it "matches CPU for softplus, log_sigmoid, leaky_relu and clamp" do
    Maurograd.seed!(27)
    cpu, other = on_both(randn(4, 5) * 4.0) do |x|
      x.softplus + x.log_sigmoid * 2.0 + x.leaky_relu(negative_slope: 0.1) * 3.0 + x.clamp(min: -1, max: 2) * 4.0
    end
    expect_match(cpu, other, tol: 1e-5)
  end

  it "matches CPU for logsumexp and log_softmax" do
    Maurograd.seed!(28)
    cpu, other = on_both(randn(3, 4, 5) * 5.0) do |x|
      x.logsumexp(axis: [1, 2], keepdims: true) + x.log_softmax(axis: 1) + x.logsumexp(axis: -1).reshape(3, 4, 1)
    end
    expect_match(cpu, other, tol: 1e-5)
  end

  it "matches CPU for BCEWithLogits" do
    Maurograd.seed!(29)
    cpu, other = on_both(randn(4, 6) * 3.0, uniform(4, 6)) do |z, y|
      Maurograd::Losses::BCEWithLogits.apply(z, y)
    end
    expect_match(cpu, other, tol: 1e-5)
  end

  it "matches CPU for solve and logdet" do
    Maurograd.seed!(30)
    a = randn(5, 5) + host_array(Array.new(25) { |k| (k % 6).zero? ? 5.0 : 0.0 }, [5, 5])
    cpu, other = on_both(a, randn(5, 3), randn(5)) do |m, b, v|
      m.solve(b).sum(axis: 1) + m.solve(v) + m.logdet
    end
    expect_match(cpu, other, tol: 1e-4)
  end

  it "matches CPU for conv_transpose2d, with its gradients" do
    Maurograd.seed!(31)
    cpu, other = on_both(randn(2, 3, 5, 5), randn(3, 4, 4, 4), randn(4)) do |x, w, b|
      x.conv_transpose2d(w, b, stride: 2, padding: 1) + x.conv_transpose2d(w, stride: 2, padding: 1, output_padding: 1).slice(2, 0...10).slice(3, 0...10)
    end
    expect_match(cpu, other, tol: 1e-4)
  end

  it "matches CPU for GroupNorm and upsample2d, with their gradients" do
    Maurograd.seed!(32)
    cpu, other = on_both(randn(2, 6, 4, 4), randn(6), randn(6)) do |x, gamma, beta|
      norm = Maurograd::Layers::GroupNorm.new(3, 6)
      norm.instance_variable_set(:@gamma, gamma)
      norm.instance_variable_set(:@beta, beta)
      norm.call(x).upsample2d(2)
    end
    expect_match(cpu, other, tol: 1e-4)
  end

  it "trains LeNet identically to CPU for a few steps (SGD with momentum, then Adam)" do
    Maurograd.seed!(9)
    x = uniform(lenet_batch, 1, 28, 28)
    rng = Random.new(9)
    y = host_array(Array.new(lenet_batch) { rng.rand(10) }, [lenet_batch], :i32)

    build = lambda do
      Maurograd.seed!(10) # same weights on both backends (initialized on the host)
      Maurograd::Layers::Sequential.new(
        Maurograd::Layers::Conv2D.new(1, 6, 5, padding: 2), Maurograd::Layers::BatchNorm2D.new(6),
        Maurograd::Layers::ReLU.new, Maurograd::Layers::MaxPool2D.new(2, stride: 2),
        Maurograd::Layers::Conv2D.new(6, 16, 5), Maurograd::Layers::ReLU.new,
        Maurograd::Layers::MaxPool2D.new(2, stride: 2), Maurograd::Layers::Flatten.new,
        Maurograd::Layers::Linear.new(400, 32), Maurograd::Layers::ReLU.new, Maurograd::Layers::Linear.new(32, 10)
      )
    end

    params = [:cpu, backend].map do |b|
      model = build.call.to(b)
      [Maurograd::Optim::SGD.new(model.parameters, lr: 0.05, momentum: 0.9),
        Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3)].each do |opt|
        2.times do
          opt.zero_grad
          logits = model.forward(Maurograd::Tensor.new(x, backend: b))
          Maurograd::Losses::CrossEntropyWithLogits.apply(logits, Maurograd::Tensor.new(y, backend: b)).backward
          opt.step
        end
      end
      # Leave out conv1's bias: it feeds BatchNorm2D, which subtracts the
      # per-channel mean, so its gradient is exactly zero in exact arithmetic
      # and both backends only compute rounding noise (~1e-7). Adam divides
      # each gradient by its own running RMS, turning that noise into
      # full-size steps of random sign - expected, not a backend mismatch.
      model.parameters.map(&:to_host).reject.with_index { |_, i| i == 1 }
    end

    expect_match(*params, tol: 1e-3)
  end
end
