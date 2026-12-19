require "ir_kernel_check"

# Maurograd::Trace: recording Ruby code on Tensors into an IR function, and
# running it.
describe Maurograd::Trace do
  include IRKernelCheck

  let(:x) { Maurograd::Tensor.new(ir_input([2, 3], :normal, :f32, 1)) }
  let(:w) { Maurograd::Tensor.new(ir_input([3, 4], :normal, :f32, 2)) }

  it "records the ops of a block into a function of its arguments, and runs it as eager does" do
    f = ->(a, b) { (a.matmul(b).tanh * 2.0).sum(axis: 1) }
    trace = Maurograd::Trace.capture(x, w) { |a, b| f.call(a, b) }
    expect(trace.function.params.map(&:type).map(&:to_s)).to be == ["f32[2,3]", "f32[3,4]"]
    expect(trace.function.body.map { |o| o.op.name }).to be == %i[matmul tanh constant mul reduce_sum]
    expect(trace.inputs.map(&:kind)).to be == %i[argument argument]
    expect(trace.updates).to be == []

    other = Maurograd::Tensor.new(ir_input([2, 3], :normal, :f32, 3))
    got = trace.call(other, w)
    expect(got).to be_a(Maurograd::Tensor)
    expect(got.requires_grad).to be == false
    expect(got.to_host).to be == f.call(other, w).to_host
  end

  it "takes host data as arguments" do
    trace = Maurograd::Trace.capture([[1.0, 2.0]]) { |a| a * 3.0 }
    expect(trace.call([[2.0, 5.0]]).to_host.to_a).to be == [[6.0, 15.0]]
    expect { trace.call([1.0, 2.0, 3.0]) }.to raise_exception(ArgumentError, message: be =~ /argument 0/)
    expect { trace.call }.to raise_exception(ArgumentError, message: be == "the trace takes 1 arguments, got 0")
  end

  it "returns the block's structure: Tensors, Arrays, Hashes, numbers and nil" do
    trace = Maurograd::Trace.capture(x) { |a| {pair: [a.exp, a.sum], scale: 2, none: nil} }
    got = trace.call(x)
    expect(got.keys).to be == %i[pair scale none]
    expect(got[:pair].map(&:to_host)).to be == [x.exp.to_host, x.sum.to_host]
    expect([got[:scale], got[:none]]).to be == [2, nil]
  end

  it "bakes Ruby values in, and makes host data turned into Tensors constants" do
    scale = 2.0
    trace = Maurograd::Trace.capture(x) { |a| (a * scale) + Maurograd::Tensor.new([1.0, 2.0, 3.0]) }
    scale = 10.0
    expect(trace.inputs.map(&:kind)).to be == %i[argument array]
    expect(trace.call(x).to_host).to be == ((x * 2.0) + Maurograd::Tensor.new([1.0, 2.0, 3.0])).to_host
    expect(scale).to be == 10.0
  end

  it "reads Tensors closed over from outside at every call" do
    bias = Maurograd::Tensor.new([1.0, 2.0, 3.0])
    trace = Maurograd::Trace.capture(x) { |a| a + bias }
    expect(trace.inputs.map(&:kind)).to be == %i[argument tensor]
    bias.data = Maurograd::CPU.array([0.0, 0.0, 1.0], :f32)
    expect(trace.call(x).to_host).to be == (x + bias).to_host
    # Either operand may be the outside one.
    trace = Maurograd::Trace.capture(x) { |a| bias - a }
    expect(trace.call(x).to_host).to be == (bias - x).to_host
  end

  it "is the default backend inside the block, and draws random numbers as eager does" do
    trace = Maurograd::Trace.capture(x) do |a|
      expect(Maurograd.backend).to be(:equal?, a.backend)
      a + Maurograd.randn(2, 3)
    end
    expect(Maurograd.backend).to be(:equal?, Maurograd::Backends.fetch(ENV.fetch("MAUROGRAD_BACKEND", "cpu")))
    Maurograd.seed!(5)
    want = x + Maurograd.randn(2, 3, backend: x.backend)
    Maurograd.seed!(5)
    expect(trace.call(x).to_host).to be == want.to_host
    expect(trace.call(x).to_host).not.to be == want.to_host
  end

  with "state" do
    let(:model) do
      Maurograd.seed!(1)
      Maurograd::Layers::Sequential.new(Maurograd::Layers::Linear.new(3, 4), Maurograd::Layers::ReLU.new, Maurograd::Layers::Linear.new(4, 2))
    end

    it "reads parameters as inputs, and writes the data and gradients the block changes back" do
      optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
      before = model.parameters.map(&:to_host)
      step = lambda do |a|
        optimizer.zero_grad
        loss = model.call(a).sum
        loss.backward
        optimizer.step
        loss
      end
      trace = Maurograd::Trace.capture(x, state: [model, optimizer]) { |a| step.call(a) }
      # Recording leaves the state alone.
      expect(model.parameters.map(&:to_host)).to be == before
      expect(model.parameters.map(&:grad)).to be == [nil] * 4
      expect(trace.inputs.map(&:kind)).to be == %i[argument] + %i[data] * 4 + %i[hyper]
      expect(trace.inputs.last.source).to be == [0, :lr, :f32]
      expect(trace.updates.map(&:kind)).to be == %i[data grad] * 4

      copy = Maurograd::Layers::Sequential.new(Maurograd::Layers::Linear.new(3, 4), Maurograd::Layers::ReLU.new, Maurograd::Layers::Linear.new(4, 2))
      copy.load_state_dict(model.state_dict)
      copy_optimizer = Maurograd::Optim::SGD.new(copy.parameters, lr: 0.1)
      2.times do
        traced_loss = trace.call(x)
        copy_optimizer.zero_grad
        loss = copy.call(x).sum
        loss.backward
        copy_optimizer.step
        expect(traced_loss.to_host).to be == loss.to_host
      end
      expect(model.parameters.map(&:to_host)).to be == copy.parameters.map(&:to_host)
      expect(model.parameters.map(&:grad)).to be == copy.parameters.map(&:grad)
    end

    it "reads gradients a parameter already has, and clears them as the block does" do
      model.parameters.each { |p| p.grad = Maurograd::CPU.full(p.shape, 1.0, :f32) }
      trace = Maurograd::Trace.capture(state: [model]) do
        first = model.parameters.first
        first.grad = nil
        model.parameters.last.grad * 2.0
      end
      expect(trace.inputs.map(&:kind).tally).to be == {data: 4, grad: 4}
      expect(trace.updates.map { |u| [u.kind, u.index] }).to be == [[:grad, nil]]
      expect(trace.call.to_a).to be == [2.0, 2.0]
      expect(model.parameters.first.grad).to be_nil
    end

    it "updates buffers, as BatchNorm2D's running statistics" do
      bn = Maurograd::Layers::BatchNorm2D.new(2)
      input = Maurograd::Tensor.new(ir_input([3, 2, 2, 2], :normal, :f32, 4))
      trace = Maurograd::Trace.capture(input, state: [bn]) { |a| bn.call(a) }
      expect(trace.updates.map(&:kind)).to be == %i[buffer buffer]
      eager = Maurograd::Layers::BatchNorm2D.new(2)
      2.times do
        expect(trace.call(input).to_host).to be == eager.call(input).to_host
      end
      expect([bn.running_mean, bn.running_var]).to be == [eager.running_mean, eager.running_var]
    end

    it "refuses state on another backend than the trace's" do
      t = Maurograd::Tensor.new([1.0], backend: :ruby)
      expect { Maurograd::Trace.capture(state: [t], backend: :cpu) { t * 2.0 } }.to raise_exception(ArgumentError, message: be =~ /state on ruby/)
      expect { Maurograd::Trace.capture(state: [Object.new]) { nil } }.to raise_exception(ArgumentError, message: be =~ /state must be/)
    end
  end

  with "what can't be traced" do
    it "raises for values read while tracing" do
      {"item" => ->(a) { a.sum.item }, "to_host" => ->(a) { a.to_host }, "to_numo" => ->(a) { a.to_numo }}.each do |call, block|
        expect { Maurograd::Trace.capture(x) { |a| block.call(a) } }.to raise_exception(Maurograd::TraceError, message: be(:start_with?, "#{call} of a traced tensor"))
      end
    end

    it "raises for seeding, nested traces and traced values used after their trace" do
      expect { Maurograd::Trace.capture(x) { |_a| Maurograd.seed!(1) } }.to raise_exception(Maurograd::TraceError, message: be =~ /seed!/)
      expect { Maurograd::Trace.capture(x) { |a| Maurograd::Trace.capture(a) { |b| b } } }.to raise_exception(Maurograd::TraceError, message: be =~ /don't nest/)
      leaked = nil
      Maurograd::Trace.capture(x) { |a| leaked = a.exp }
      expect { leaked + 1.0 }.to raise_exception(Maurograd::TraceError, message: be =~ /outside its trace/)
      expect(Maurograd::Trace.current).to be_nil
    end

    it "raises when backward reaches a tensor that isn't state" do
      weight = Maurograd::Tensor.new(ir_input([3], :normal, :f32, 5), requires_grad: true)
      expect { Maurograd::Trace.capture(x) { |a| (a * weight).sum.backward } }.to raise_exception(Maurograd::TraceError, message: be =~ /not state of the trace/)
      expect(weight.grad).to be_nil
      # As state, it works.
      trace = Maurograd::Trace.capture(x, state: [weight]) do |a|
        (a * weight).sum.backward
        nil
      end
      trace.call(x)
      expect(weight.backend.to_host(weight.grad)).to be == x.sum(axis: 0).to_host
    end
  end
end
