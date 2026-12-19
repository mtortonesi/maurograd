require "ir_kernel_check"
require "training_models"

# Whole training steps (zero_grad, forward, loss, backward, optimizer step)
# traced with the model and optimizer as state, and run, against the same
# steps run eagerly from the same weights: the same losses, parameters,
# gradients and buffers, bit for bit.
describe "Tracing training steps" do
  include IRKernelCheck

  models = TrainingModels::MODELS

  optimizers = {
    "SGD" => [->(ps) { Maurograd::Optim::SGD.new(ps, lr: 0.05) }, 3],
    "SGD with momentum and weight decay" => [->(ps) { Maurograd::Optim::SGD.new(ps, lr: 0.05, momentum: 0.9, weight_decay: 0.01) }, 1],
    "Adam" => [->(ps) { Maurograd::Optim::Adam.new(ps, lr: 0.01) }, 1]
  }

  # Steps with a fresh model and optimizer (seeded), traced or eager; the
  # losses and the final state, as host arrays.
  train = lambda do |backend, spec, make_optimizer, steps, traced, x, y|
    Maurograd.seed!(3)
    model = spec[:build].call.to(backend)
    optimizer = make_optimizer.call(model.parameters)
    step = lambda do |xs, ys|
      optimizer.zero_grad
      loss = spec[:loss].call(model.call(xs), ys)
      loss.backward
      optimizer.step
      loss
    end
    trace = traced && Maurograd::Trace.capture(x, y, state: [model, optimizer]) { |xs, ys| step.call(xs, ys) }
    values = steps.times.map do |k|
      Maurograd.seed!(100 + k) # the same Dropout masks for both
      (trace ? trace.call(x, y) : step.call(x, y)).to_host
    end
    [values, model.state_dict.transform_values(&:to_a), model.parameters.map { |p| p.backend.to_host(p.grad).to_a }]
  end

  %i[cpu ruby mlx].each do |backend|
    models.each do |label, spec|
      optimizers.each do |opt_label, (make_optimizer, steps)|
        it "matches eager for #{label} and #{opt_label} on #{backend}" do
          skip_unless_backend(backend)
          x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1), backend: backend)
          y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2), backend: backend)
          eager = train.call(backend, spec, make_optimizer, steps, false, x, y)
          traced = train.call(backend, spec, make_optimizer, steps, true, x, y)
          expect(traced).to be == eager
        end
      end
    end
  end

  it "traces evaluation under no_grad, BatchNorm2D using its running statistics" do
    Maurograd.seed!(4)
    model = models["a CNN with BatchNorm2D, max pooling and Dropout"][:build].call
    model.load_state_dict(model.state_dict.merge("layers.1.running_mean" => Maurograd::CPU.array([0.1, -0.2, 0.3], :f32)))
    model.eval
    x = Maurograd::Tensor.new(ir_input([2, 1, 8, 8], :normal, :f32, 5))
    trace = Maurograd.no_grad { Maurograd::Trace.capture(x, state: [model]) { |a| model.call(a).softmax } }
    expect(trace.updates).to be == []
    expect(trace.function.body.map { |o| o.op.name }).not.to be(:include?, :random_bernoulli)
    expect(trace.call(x).to_host).to be == Maurograd.no_grad { model.call(x).softmax }.to_host
  end
end
