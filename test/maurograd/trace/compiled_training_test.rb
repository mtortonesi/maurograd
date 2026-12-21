require "ir_kernel_check"
require "training_models"

# Compiled training steps (Maurograd.compile with the model, the optimizer
# and an EMA as state) against the same steps run eagerly, over several
# steps: the optimizers' state arrays (momentum, moment estimates,
# averages) are read and written back at every call, and the numbers that
# change from step to step (Adam's bias corrections, the learning rate a
# scheduler sets, EMA's warmup decay) are passed in. Losses, parameters,
# gradients, buffers, optimizer state and averages match, bit for bit.
describe "Compiled training steps" do
  include IRKernelCheck

  models = TrainingModels::MODELS

  optimizers = {
    "SGD" => ->(ps) { Maurograd::Optim::SGD.new(ps, lr: 0.05) },
    "SGD with momentum and weight decay" => ->(ps) { Maurograd::Optim::SGD.new(ps, lr: 0.05, momentum: 0.9, weight_decay: 0.01) },
    "Adam" => ->(ps) { Maurograd::Optim::Adam.new(ps, lr: 0.01) },
    "Adam with weight decay" => ->(ps) { Maurograd::Optim::Adam.new(ps, lr: 0.01, betas: [0.8, 0.99], weight_decay: 0.1) }
  }

  # Steps with a fresh model, optimizer and EMA (seeded), compiled or
  # eager, with a scheduler stepped between calls; what they leave, as
  # host arrays and numbers.
  def train(backend, spec, make_optimizer, steps, compiled, x, y, schedule: nil)
    Maurograd.seed!(3)
    model = spec[:build].call.to(backend)
    optimizer = make_optimizer.call(model.parameters)
    ema = Maurograd::Optim::EMA.new(model.parameters, decay: 0.95, warmup: true)
    scheduler = schedule&.call(optimizer)
    step = lambda do |xs, ys|
      optimizer.zero_grad
      loss = spec[:loss].call(model.call(xs), ys)
      loss.backward
      optimizer.step
      ema.update
      loss
    end
    step = Maurograd.compile(model, optimizer, ema, &step) if compiled
    losses = steps.times.map do |k|
      Maurograd.seed!(100 + k) # the same Dropout masks for both
      loss = step.call(x, y).to_host
      scheduler&.step
      loss
    end
    host = ->(arrays) { arrays.map { |a| a && Maurograd::CPU.host(a).to_a } }
    state = optimizer.trace_array_names.to_h { |ivar| [ivar, host.call(optimizer.instance_variable_get(ivar))] }
    {
      losses: losses, weights: model.state_dict.transform_values(&:to_a),
      grads: host.call(model.parameters.map(&:grad)), state: state, averages: host.call(ema.averages),
      ruby: [optimizer.respond_to?(:t) && optimizer.t, optimizer.lr, ema.updates],
      traces: compiled && step.trace_count
    }
  end

  def compare(backend, spec, make_optimizer, steps, **options)
    x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1), backend: backend)
    y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2), backend: backend)
    eager = train(backend, spec, make_optimizer, steps, false, x, y, **options)
    compiled = train(backend, spec, make_optimizer, steps, true, x, y, **options)
    expect(compiled.except(:traces)).to be == eager.except(:traces)
    compiled[:traces]
  end

  %i[cpu ruby mlx].each do |backend|
    models.each do |label, spec|
      optimizers.each do |opt_label, make_optimizer|
        it "matches eager over 4 steps for #{label}, #{opt_label} and EMA on #{backend}" do
          skip_unless_backend(backend)
          # Two traces: before the optimizer has state (momentum, moments),
          # and after; one for plain SGD, whose steps start with zero_grad
          # and so never read the gradients the first call made.
          expect(compare(backend, spec, make_optimizer, 4)).to be == ((opt_label == "SGD") ? 1 : 2)
        end
      end
    end

    it "takes the learning rate a scheduler sets at every call, without tracing again, on #{backend}" do
      skip_unless_backend(backend)
      schedule = ->(o) { Maurograd::Optim::CosineAnnealingLR.new(o, t_max: 10, eta_min: 1e-4, warmup: 2) }
      expect(compare(backend, models["an MLP with cross-entropy"], optimizers["Adam"], 6, schedule: schedule)).to be == 2
    end
  end

  it "traces again when a hyperparameter becomes zero or stops being zero" do
    # With lr 0.0, SGD leaves its update term out, as eager does: traces
    # without momentum, with it, and with lr 0 at the third call; with lr
    # back, the fourth and fifth calls reuse the second.
    schedule = ->(o) { Maurograd::Optim::LambdaLR.new(o) { |t| [1.0, 1.0, 0.0, 0.5][t] || 1.0 } }
    sgd = optimizers["SGD with momentum and weight decay"]
    expect(compare(:cpu, models["an MLP with cross-entropy"], sgd, 5, schedule: schedule)).to be == 3
  end

  it "takes several steps in one call, of one optimizer or more" do
    Maurograd.seed!(5)
    spec = models["an MLP with cross-entropy"]
    x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1))
    y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2))
    run = lambda do |compiled|
      Maurograd.seed!(3)
      model = spec[:build].call
      first, second = model.parameters.each_slice(2).to_a
      adam = Maurograd::Optim::Adam.new(first, lr: 0.01)
      sgd = Maurograd::Optim::SGD.new(second, lr: 0.05, momentum: 0.5)
      step = lambda do |xs, ys|
        2.times do
          [adam, sgd].each(&:zero_grad)
          spec[:loss].call(model.call(xs), ys).backward
          adam.step
          sgd.step
        end
        model.call(xs).sum
      end
      step = Maurograd.compile(model, adam, sgd, &step) if compiled
      values = 3.times.map { step.call(x, y).to_host }
      [values, model.state_dict.transform_values(&:to_a), adam.t]
    end
    eager = run.call(false)
    expect(run.call(true)).to be == eager
    expect(eager.last).to be == 6
  end

  it "traces again when the optimizer's state appears, gradients already there" do
    spec = models["an MLP with cross-entropy"]
    x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1))
    y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2))
    run = lambda do |compiled|
      Maurograd.seed!(3)
      model = spec[:build].call
      optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.05, momentum: 0.9)
      spec[:loss].call(model.call(x), y).backward # gradients, no velocities yet
      step = lambda do |xs, ys|
        spec[:loss].call(model.call(xs), ys).backward # accumulating
        optimizer.step
        optimizer.zero_grad
      end
      step = Maurograd.compile(model, optimizer, &step) if compiled
      3.times { step.call(x, y) }
      [model.state_dict.transform_values(&:to_a), compiled && step.trace_count]
    end
    eager, = run.call(false)
    weights, traces = run.call(true)
    expect(weights).to be == eager
    expect(traces).to be == 2
  end

  it "puts the optimizers' Ruby state back when a call traces again" do
    model = models["an MLP with cross-entropy"][:build].call
    optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 0.01)
    x = Maurograd::Tensor.new(ir_input([4, 6], :normal, :f32, 1))
    step = Maurograd.compile(model, optimizer) do |xs|
      optimizer.zero_grad
      model.call(xs).sum.backward
      optimizer.step
    end
    3.times { step.call(x) }
    expect(optimizer.t).to be == 3
    optimizer.lr = 0.0 # changes Adam's ops: traced again, counted once
    step.call(x)
    expect([optimizer.t, step.trace_count]).to be == [4, 3]
  end

  it "refuses optimizers that step in compiled code without being its state, and schedulers stepping in it" do
    model = models["an MLP with cross-entropy"][:build].call
    optimizer = Maurograd::Optim::SGD.new(model.parameters, lr: 0.1)
    x = Maurograd::Tensor.new(ir_input([4, 6], :normal, :f32, 1))
    body = lambda do |xs|
      optimizer.zero_grad
      model.call(xs).sum.backward
      optimizer.step
    end
    expect { Maurograd.compile(model, &body).call(x) }.to raise_exception(Maurograd::TraceError, message: be =~ /SGD steps in traced code but isn't its state/)
    scheduler = Maurograd::Optim::StepLR.new(optimizer, step_size: 1)
    stepping = Maurograd.compile(model, optimizer) { |xs| body.call(xs).tap { scheduler.step } }
    expect { stepping.call(x) }.to raise_exception(Maurograd::TraceError, message: be =~ /LR schedulers step outside compiled code/)
    expect([scheduler.step_count, optimizer.lr]).to be == [0, 0.1]
  end
end
