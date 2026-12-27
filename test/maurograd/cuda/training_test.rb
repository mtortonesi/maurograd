require "maurograd"
require "ir_kernel_check"
require "training_models"
require "cuda_tests"

# Training on the CUDA backend: against the CPU, within rounding, and
# compiled (Maurograd.compile) against eager, bit for bit.
describe "Training on CUDA" do
  include IRKernelCheck
  include CUDATests

  optimizers = {
    "SGD with momentum and weight decay" => ->(ps) { Maurograd::Optim::SGD.new(ps, lr: 0.05, momentum: 0.9, weight_decay: 0.01) },
    # eps well above the gradients' rounding: Adam divides a gradient by its
    # own size, so where one cancels to 1e-9, all rounding, the default
    # 1e-8 makes a step of it, different on each backend.
    "Adam" => ->(ps) { Maurograd::Optim::Adam.new(ps, lr: 0.01, eps: 1e-5) }
  }
  layers = Maurograd::Layers
  models = TrainingModels::MODELS.merge(
    "an MLP with Dropout, wider than a reduction's pass" => {
      build: -> { layers::Sequential.new(layers::Linear.new(300, 70), layers::Tanh.new, layers::Dropout.new(0.2), layers::Linear.new(70, 10)) },
      input: [64, 300], target: [[64], [:indices, 10]],
      loss: ->(out, y) { Maurograd::Losses::CrossEntropyWithLogits.apply(out, y) }
    }
  )

  # The losses of some steps from a seeded model, and its parameters after.
  def train(backend, spec, optimizer, compiled: false, steps: 5)
    x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1), backend: backend)
    y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2), backend: backend)
    Maurograd.seed!(3)
    model = spec[:build].call.to(backend)
    opt = optimizer.call(model.parameters)
    step = lambda do |xs, ys|
      opt.zero_grad
      loss = spec[:loss].call(model.call(xs), ys)
      loss.backward
      opt.step
      loss
    end
    step = Maurograd.compile(model, opt, &step) if compiled
    [*steps.times.map { step.call(x, y).to_host }, *model.parameters.map(&:to_host)]
  end

  models.each do |label, spec|
    optimizers.each do |name, optimizer|
      it "trains #{label} as the CPU does, eager and compiled, with #{name}" do
        needs_cudnn if label.match?(/CNN|Conv/)
        want = train(:cpu, spec, optimizer)
        eager = train(:cuda, spec, optimizer)
        # The bias of a convolution before BatchNorm2D has no gradient but
        # rounding, different on each backend (see fixtures/cross_backend.rb).
        rounding = label.include?("BatchNorm2D") ? 5 + 1 : nil # after the losses and the weight
        want.zip(eager).each_with_index { |(w, g), i| expect(rel_err(g, w)).to be < 1e-4 unless i == rounding }
        expect(train(:cuda, spec, optimizer, compiled: true)).to be == eager
      end
    end
  end
end
