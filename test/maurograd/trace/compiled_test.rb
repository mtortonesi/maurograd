require "ir_kernel_check"

# Maurograd.compile: code traced on its first call and run from a cache of
# traces, traced again when what a trace depends on changes.
describe Maurograd::Compiled do
  include IRKernelCheck

  layers = Maurograd::Layers

  let(:x) { Maurograd::Tensor.new(ir_input([4, 6], :normal, :f32, 1)) }
  let(:y) { Maurograd::Tensor.new(ir_input([4], [:indices, 3], :f32, 2)) }

  def mlp
    Maurograd.seed!(3)
    Maurograd::Layers::Sequential.new(Maurograd::Layers::Linear.new(6, 8), Maurograd::Layers::ReLU.new, Maurograd::Layers::Linear.new(8, 3))
  end

  def sgd_step(model, optimizer)
    lambda do |xs, ys|
      optimizer.zero_grad
      loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(xs), ys)
      loss.backward
      optimizer.step
      loss
    end
  end

  def input(shape, seed, dtype = :f32) = Maurograd::Tensor.new(ir_input(shape, :normal, dtype, seed))

  it "traces on the first call, then runs the trace, with eager's results" do
    f = ->(a, b) { (a.matmul(b).tanh * 2.0).sum(axis: 1) }
    w = input([6, 5], 3)
    compiled = Maurograd.compile { |a, b| f.call(a, b) }
    expect(compiled.trace_count).to be == 0
    3.times do |k|
      a = input([4, 6], 10 + k)
      got = compiled.call(a, w)
      expect(got).to be_a(Maurograd::Tensor)
      expect(got.requires_grad).to be == false
      expect(got.to_host).to be == f.call(a, w).to_host
    end
    expect(compiled.trace_count).to be == 1
    expect(compiled[x, w].to_host).to be == f.call(x, w).to_host
  end

  it "doesn't make results require grad, nor record them" do
    w = Maurograd::Tensor.new(ir_input([6, 2], :normal, :f32, 3), requires_grad: true)
    got = Maurograd.compile { |a| a.matmul(w) }.call(x)
    expect(got.requires_grad).to be == false
    expect(w.grad).to be_nil
  end

  it "traces again for arguments of other shapes or dtypes, keeping one trace for each" do
    compiled = Maurograd.compile { |a| a.exp.sum(axis: 0) }
    [[4, 6], [3, 6], [4, 6], [3, 6]].each_with_index do |shape, k|
      a = input(shape, k)
      expect(compiled.call(a).to_host).to be == a.exp.sum(axis: 0).to_host
    end
    expect(compiled.trace_count).to be == 2
    a = input([4, 6], 5, :f64)
    expect(compiled.call(a).to_host).to be == a.exp.sum(axis: 0).to_host
    expect(compiled.trace_count).to be == 3
    expect(compiled.traces.map { |t| t.function.params.first.type.to_s }).to be == ["f32[4,6]", "f32[3,6]", "f64[4,6]"]
  end

  it "takes host data and numbers as arguments, numbers as 0-d arrays: new values don't trace again" do
    compiled = Maurograd.compile { |a, scale| a * scale }
    expect(compiled.call([[1.0, 2.0]], 3.0).to_host.to_a).to be == [[3.0, 6.0]]
    expect(compiled.call([[1.0, 2.0]], 0.5).to_host.to_a).to be == [[0.5, 1.0]]
    expect(compiled.trace_count).to be == 1
  end

  it "bakes the Ruby values the code reads in" do
    scale = 2.0
    compiled = Maurograd.compile { |a| a * scale }
    expect(compiled.call(x).to_host).to be == (x * 2.0).to_host
    scale = 10.0
    expect(compiled.call(x).to_host).to be == (x * 2.0).to_host
    expect(scale).to be == 10.0
    expect(compiled.clear.call(x).to_host).to be == (x * 10.0).to_host
    expect(compiled.trace_count).to be == 2
  end

  it "compiles a module's forward pass, the module as state" do
    model = mlp
    forward = Maurograd.compile(model)
    expect(forward.state).to be == [model]
    expect(forward.call(x).to_host).to be == model.call(x).to_host
    model.parameters.first.data = (model.parameters.first * 2.0).data
    expect(forward.call(x).to_host).to be == model.call(x).to_host
    expect(forward.trace_count).to be == 1
    expect(forward.function(x).name).to be == :forward
  end

  it "traces again for gradients enabled or not, and for train or eval mode" do
    Maurograd.seed!(5)
    model = layers::Sequential.new(layers::Linear.new(6, 6), layers::Dropout.new(0.5))
    forward = Maurograd.compile(model)
    eager = ->(a) { model.call(a).to_host }
    Maurograd.seed!(6)
    train = forward.call(x).to_host
    Maurograd.seed!(6)
    expect(train).to be == eager.call(x)
    model.eval
    expect(forward.call(x).to_host).to be == eager.call(x)
    expect(forward.function(x).body.map { |o| o.op.name }).not.to be(:include?, :random_bernoulli)
    expect(Maurograd.no_grad { forward.call(x) }.to_host).to be == eager.call(x)
    expect(forward.trace_count).to be == 3
    model.train
    Maurograd.seed!(7)
    train = forward.call(x).to_host
    Maurograd.seed!(7)
    expect(train).to be == eager.call(x)
    expect(forward.trace_count).to be == 3
  end

  it "runs a training step traced once, as many steps as eager: it never reads the gradients it starts with" do
    eager_model = mlp
    eager_step = sgd_step(eager_model, Maurograd::Optim::SGD.new(eager_model.parameters, lr: 0.1))
    model = mlp
    optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
    step = Maurograd.compile(model, optimizer, &sgd_step(model, optimizer))
    5.times do |k|
      xs = input([4, 6], 20 + k)
      expect(step.call(xs, y).to_host).to be == eager_step.call(xs, y).to_host
    end
    expect(step.trace_count).to be == 1
    expect(model.state_dict.transform_values(&:to_a)).to be == eager_model.state_dict.transform_values(&:to_a)
    expect(model.parameters.map { |p| p.grad.to_a }).to be == eager_model.parameters.map { |p| p.grad.to_a }
  end

  it "traces code that adds to the gradients again once there are gradients, as eager adds to them" do
    accumulate = ->(model) { ->(xs, ys) { Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(xs), ys).backward && nil } }
    eager_model = mlp
    eager_step = accumulate.call(eager_model)
    model = mlp
    step = Maurograd.compile(model, &accumulate.call(model))
    4.times do |k|
      xs = input([4, 6], 40 + k)
      step.call(xs, y)
      eager_step.call(xs, y)
    end
    expect(step.trace_count).to be == 2
    expect(model.state_dict.transform_values(&:to_a)).to be == eager_model.state_dict.transform_values(&:to_a)
    expect(model.parameters.map { |p| p.grad.to_a }).to be == eager_model.parameters.map { |p| p.grad.to_a }
  end

  it "traces again when a state tensor is replaced, or its type changes" do
    model = layers::Linear.new(6, 2)
    forward = Maurograd.compile(model)
    expect(forward.call(x).to_host).to be == model.call(x).to_host
    model.weights = Maurograd::Tensor.new(ir_input([2, 6], :normal, :f32, 9), requires_grad: true)
    expect(forward.call(x).to_host).to be == model.call(x).to_host
    expect(forward.trace_count).to be == 2
    model.parameters.first.data = ir_input([2, 6], :normal, :f64, 9)
    model.parameters.last.data = ir_input([2], :normal, :f64, 10)
    expect(forward.call(input([4, 6], 1, :f64)).to_host).to be == model.call(input([4, 6], 1, :f64)).to_host
    expect(forward.trace_count).to be == 3
  end

  it "traces code that reads the gradients again once there are gradients (an optimizer's step skips none)" do
    model = mlp
    optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
    update = Maurograd.compile(model, optimizer) { optimizer.step }
    before = model.state_dict.transform_values(&:to_a)
    update.call # no gradients: nothing to update
    expect(model.state_dict.transform_values(&:to_a)).to be == before
    Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(input([4, 6], 50)), y).backward
    update.call
    expect(model.state_dict.transform_values(&:to_a)).not.to be == before
    expect(update.trace_count).to be == 2
  end

  it "runs the same trace when gradients are cleared" do
    eager_model = mlp
    eager_step = sgd_step(eager_model, Maurograd::Optim::SGD.new(eager_model.parameters, lr: 0.1))
    model = mlp
    optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
    step = Maurograd.compile(model, optimizer, &sgd_step(model, optimizer))
    3.times do |k|
      [model, eager_model].each { |m| m.parameters.each { |p| p.grad = nil } } if k == 2
      xs = input([4, 6], 30 + k)
      expect(step.call(xs, y).to_host).to be == eager_step.call(xs, y).to_host
    end
    expect(step.trace_count).to be == 1
    expect(model.state_dict.transform_values(&:to_a)).to be == eager_model.state_dict.transform_values(&:to_a)
  end

  it "traces again when a buffer changes type or is gone" do
    shift = Class.new(Maurograd::Layers::Module) do
      buffers :offset
      attr_accessor :offset

      def forward(x) = @offset ? x + Maurograd::Tensor.wrap(@offset, x.backend) : x * 2.0
    end.new
    forward = Maurograd.compile(shift)
    expect(forward.call(x).to_host).to be == (x * 2.0).to_host
    native = ->(values) { Maurograd.backend.from(Maurograd::CPU.array(values, :f32)) }
    shift.offset = native.call([0.5, -0.5, 1.0, 2.0, 3.0, 4.0])
    expect(forward.call(x).to_host).to be == shift.call(x).to_host
    shift.offset = native.call([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    expect(forward.call(x).to_host).to be == shift.call(x).to_host
    expect(forward.trace_count).to be == 2
    shift.offset = native.call([1.0])
    expect(forward.call(x).to_host).to be == shift.call(x).to_host
    expect(forward.trace_count).to be == 3
    shift.offset = nil
    expect(forward.call(x).to_host).to be == (x * 2.0).to_host
    expect(forward.trace_count).to be == 3
  end

  it "traces again when a tensor it closes over changes type" do
    bias = input([6], 4)
    compiled = Maurograd.compile { |a| a + bias }
    expect(compiled.call(x).to_host).to be == (x + bias).to_host
    bias.data = Maurograd::CPU.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], :f32)
    expect(compiled.call(x).to_host).to be == (x + bias).to_host
    expect(compiled.trace_count).to be == 1
    bias.data = ir_input([1], :normal, :f32, 5)
    expect(compiled.call(x).to_host).to be == (x + bias).to_host
    expect(compiled.trace_count).to be == 2
    expect(compiled.traces.size).to be == 2
    # Both kept: changing back and forth traces no more.
    bias.data = Maurograd::CPU.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], :f32)
    expect(compiled.call(x).to_host).to be == (x + bias).to_host
    bias.data = ir_input([1], :normal, :f32, 6)
    expect(compiled.call(x).to_host).to be == (x + bias).to_host
    expect(compiled.trace_count).to be == 2
  end

  it "runs on the backend of its arguments and state, or the one it is given" do
    cpu_x = Maurograd::Tensor.new(ir_input([4, 6], :normal, :f32, 1), backend: :cpu)
    ruby_x = Maurograd::Tensor.new(ir_input([4, 6], :normal, :f32, 1), backend: :ruby)
    compiled = Maurograd.compile { |a| a.exp }
    expect(compiled.call(cpu_x).backend).to be == Maurograd::Backends::CPU
    expect(compiled.call(cpu_x).to_host).to be == cpu_x.exp.to_host
    expect(compiled.call(ruby_x).backend).to be == Maurograd::Backends.fetch(:ruby)
    expect(compiled.call(ruby_x).to_host).to be == ruby_x.exp.to_host
    expect(compiled.trace_count).to be == 2
    on_ruby = Maurograd.compile(backend: :ruby) { |a| a.exp }
    got = on_ruby.call(cpu_x)
    expect(got.backend).to be == Maurograd::Backends.fetch(:ruby)
    expect(got.to_host).to be == ruby_x.exp.to_host
  end

  it "runs a compiled function called while tracing into the trace" do
    inner = Maurograd.compile { |a| a.tanh * 3.0 }
    outer = Maurograd.compile { |a| inner.call(a).sum }
    expect(outer.call(x).to_host).to be == (x.tanh * 3.0).sum.to_host
    expect(inner.trace_count).to be == 0
    expect(outer.function(x).body.map { |o| o.op.name }).to be(:include?, :tanh)
  end

  it "gives the trace and its optimized function without running it" do
    w = input([6], 3)
    compiled = Maurograd.compile(w) { |a| (a * 1.0) + w }
    trace = compiled.trace(x)
    expect(trace).to be_a(Maurograd::Trace)
    expect(compiled.function(x)).to be == trace.optimized
    expect(trace.optimized.body.map { |o| o.op.name }).to be == %i[add]
    expect(compiled.trace_count).to be == 1
    expect(compiled.inspect).to be == "#<Maurograd::Compiled @compiled: 1 traces>"
  end

  it "warns once when it has traced more than #{Maurograd::Compiled::TRACE_WARNING} times" do
    compiled = Maurograd.compile { |a| a + 1.0 }
    warnings = []
    compiled.define_singleton_method(:warn) { |message| warnings << message }
    12.times { |k| compiled.call(Maurograd::Tensor.new(Array.new(k + 1, 1.0))) }
    expect(compiled.trace_count).to be == 12
    expect(warnings.size).to be == 1
    expect(warnings.first).to be =~ /traced 9 times/
  end

  it "keeps nothing when tracing fails" do
    compiled = Maurograd.compile { |a| a.sum.item }
    expect { compiled.call(x) }.to raise_exception(Maurograd::TraceError, message: be =~ /item/)
    expect(compiled.trace_count).to be == 0
    expect(compiled.traces).to be == []
  end

  it "refuses what it can't compile" do
    expect { Maurograd.compile }.to raise_exception(ArgumentError, message: be =~ /a block, or one Layers::Module/)
    expect { Maurograd.compile(mlp, mlp) }.to raise_exception(ArgumentError, message: be =~ /a block, or one Layers::Module/)
    expect { Maurograd.compile(:model) {} }.to raise_exception(ArgumentError, message: be =~ /state must be/)
    expect { Maurograd::Compiled.new }.to raise_exception(ArgumentError, message: be =~ /needs a block/)
  end

  %i[ruby mlx].each do |backend|
    it "runs a training step on #{backend} as many steps as eager, bit for bit" do
      skip_unless_backend(backend)
      eager_model = mlp.to(backend)
      eager_step = sgd_step(eager_model, Maurograd::Optim::SGD.new(eager_model.parameters, lr: 0.1))
      model = mlp.to(backend)
      optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
      step = Maurograd.compile(model, optimizer, &sgd_step(model, optimizer))
      ys = y.to(backend)
      4.times do |k|
        xs = input([4, 6], 20 + k).to(backend)
        expect(step.call(xs, ys).to_host).to be == eager_step.call(xs, ys).to_host
      end
      expect(model.state_dict.transform_values(&:to_a)).to be == eager_model.state_dict.transform_values(&:to_a)
    end
  end
end
