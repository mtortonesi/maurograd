# Where the time of a compiled training step goes, kernel by kernel.
#
#   bundle exec ruby bench/mnist/profile_maurograd.rb mlp|lenet cpu|cuda [STEPS]
#
# First the whole step, eager and compiled: its time when steps follow one
# another, as in training, and on CUDA the part of it Ruby takes to launch
# the kernels, without waiting for them. Where the two are close, the GPU
# waits for Ruby.
#
# Then every kernel of the compiled plan, with a stopwatch around each call.
# On CUDA it waits for the GPU after each, so that the time is the kernel's
# own; "launch" is the same call without waiting. Waiting keeps the GPU from
# working while Ruby prepares the next kernel, so these times add up to more
# than the step's. profile_pytorch.py does the same for PyTorch.
#
# Last, on the CPU, what the convolutions' matrix products take alone, and
# the forward ones' im2col (copying each receptive field to a row): the rest
# is other copying and allocating memory.
#
# Data and weights are random: nothing to download or prepare.
require_relative "../threads"
$LOAD_PATH.unshift(File.expand_path("../../lib", __dir__))
require "maurograd"
require_relative "models"

name, device, steps = ARGV
abort "usage: profile_maurograd.rb mlp|lenet cpu|cuda [STEPS]" unless MODELS.key?(name) && %w[cpu cuda].include?(device)
device = device.to_sym
steps = Integer(steps || 200)
begin
  Maurograd.backend = device
rescue LoadError, ArgumentError => e
  abort e.message
end
WAIT = (device == :cuda) ? -> { Maurograd::CUDA.synchronize } : -> {}

# LeNet's convolutions, by the shape of their weights: stride, padding.
LENET_WINDOWS = {[6, 1, 5, 5] => [1, 2], [16, 6, 5, 5] => [1, 0]}.freeze

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC) * 1000.0

def median(xs)
  s = xs.sort
  (s[(s.size - 1) / 2] + s[s.size / 2]) / 2.0
end

# A training step on one batch of 128, compiled or not.
def training_step(name, compiled)
  Maurograd.seed!(1)
  model = MODELS.fetch(name).call
  model.to(Maurograd.backend)
  model.train
  optimizer = (name == "mlp") ? Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3) : Maurograd::Optim::SGD.new(model.parameters, lr: 0.01)
  x = Maurograd.randn(128, *((name == "mlp") ? [784] : [1, 28, 28]))
  y = Maurograd::Tensor.new(Maurograd::CPU.array(Array.new(128) { |i| i % 10 }, :i32))
  code = lambda do |input, target|
    optimizer.zero_grad
    loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.call(input), target)
    loss.backward
    optimizer.step
    loss
  end
  code = Maurograd.compile(model, optimizer, &code) if compiled
  [code, x, y]
end

# Times every call the plan makes: of the backend's kernels, through its
# kernel table, and of the fused kernels.
class Stopwatch
  attr_accessor :wait
  attr_reader :calls

  def initialize(executor)
    @calls = []
    watch = self
    kernels = executor.instance_variable_get(:@kernels)
    table = Object.new
    (kernels.public_methods - Object.new.public_methods).each do |kernel|
      table.define_singleton_method(kernel) { |*args| watch.time(kernel, args) { kernels.public_send(kernel, *args) } }
    end
    executor.instance_variable_set(:@kernels, table)
    return unless executor.respond_to?(:runners)

    runners = executor.runners.zip(executor.partition.groups).map do |runner, group|
      ops = group.operations.map { |o| o.op.name }.uniq - %i[constant broadcast_to reshape]
      label = "fused #{ops.join("+")}"
      ->(arrays) { watch.time(label, [group.kernel]) { runner.call(arrays) } }
    end
    executor.instance_variable_set(:@runners, runners)
  end

  def time(label, args)
    # Read first: on CUDA, a released array has no shape.
    shapes = args.select { |a| a.respond_to?(:shape) }.map { |a| a.shape.dup }
    start = now
    result = yield
    WAIT.call if @wait
    @calls << [label, shapes, now - start]
    result
  end
end

puts "#{name} on #{device}, maurograd #{Maurograd::VERSION}, batch 128, threads: #{BENCH_THREADS}"
puts "\nWhole step, ms        in a row     launch"
compiled = nil
[false, true].each do |compile|
  step, x, y = training_step(name, compile)
  20.times { step.call(x, y) }
  WAIT.call
  in_a_row = Array.new(5) do
    start = now
    (steps / 5).times { step.call(x, y) }
    WAIT.call
    (now - start) / (steps / 5)
  end
  launch = Array.new(steps / 4) do
    start = now
    step.call(x, y)
    (now - start).tap { WAIT.call }
  end
  puts format("%-18s %11.3f %10s", compile ? "compiled" : "eager", median(in_a_row), (device == :cuda) ? format("%.3f", median(launch)) : "-")
  compiled = [step, x, y] if compile
end

step, x, y = compiled
watch = Stopwatch.new(step.traces.last.executor)
profile = lambda do |wait|
  watch.wait = wait
  runs = Array.new(steps / 2) do
    watch.calls.clear
    step.call(x, y)
    WAIT.call
    watch.calls.dup
  end
  # The plan makes the same calls at every step: the median of each.
  runs.first.each_index.map { |i| [*runs.first[i].first(2), median(runs.map { |calls| calls[i].last })] }
end
alone = profile.call(true)
launched = profile.call(false)
total = alone.sum(&:last)

rows = alone.zip(launched).group_by { |(label, shapes, _), _| [label, shapes] }
  .map { |(label, shapes), calls| [label, shapes, calls.size, calls.sum { |a, _| a.last }, calls.sum { |_, l| l.last }] }
  .sort_by { |row| -row[3] }
shown = 24
launch_column = ->(ms) { (device == :cuda) ? format("%.3f", ms) : "-" }
puts "\nKernels of the compiled step        ms       %     launch  calls  on"
rows.first(shown).each do |label, shapes, calls, ms, launch|
  puts format("%-32s %7.3f %6.1f%% %9s %6d  %s", label[0, 32], ms, 100 * ms / total, launch_column.call(launch), calls, shapes.first(3).map { |s| s.join("x") }.join(", "))
end
rest = rows.drop(shown)
puts format("%-32s %7.3f %6.1f%% %9s %6d", "the others", rest.sum { |r| r[3] }, 100 * rest.sum { |r| r[3] } / total, launch_column.call(rest.sum(&:last)), rest.sum { |r| r[2] }) if rest.any?
puts format("%-32s %7.3f %6.1f%% %9s %6d", "all", total, 100.0, launch_column.call(launched.sum(&:last)), alone.size)

if device == :cuda
  idle = Array.new(1000) do
    start = now
    WAIT.call
    now - start
  end
  puts format("\nWaiting for an idle GPU takes %.4f ms, which is in each call above.", median(idle))
  puts "GPU: #{Maurograd::CUDA.device_info[:name]}, cuDNN #{Maurograd::CUDA.cudnn_version&.join(".")}"
end

exit if device == :cuda || rows.none? { |label, *| label.to_s.start_with?("conv") }

# A convolution is a product of x's receptive fields, one a row, and the
# weights; its gradients are products of the same sizes.
puts "\nConvolutions, ms                 all  product   im2col"
time_alone = lambda do |&code|
  median(Array.new(steps / 2) do
    start = now
    code.call
    now - start
  end)
end
rows.each do |label, shapes, _, ms|
  next unless label.to_s.start_with?("conv")

  # Images, channels out, and the fields' size and number.
  fields, field, out =
    case label
    when :conv2d_saving, :conv2d
      _, w = shapes
      y = rows.find { |l, s, *| l.to_s.start_with?("fused") && s.first[1] == w[0] && s.first.size == 4 }[1].first
      [y[0] * y[2] * y[3], w[1..].reduce(:*), w[0]]
    when :conv_transpose2d
      g, w = shapes
      [g[0] * g[2] * g[3], w[1..].reduce(:*), w[0]]
    else
      g = shapes[-1]
      w = rows.find { |l, s, *| l == :conv2d_saving && s[1][0] == g[1] }[1][1]
      [g[0] * g[2] * g[3], w[1..].reduce(:*), g[1]]
    end
  random = ->(*shape) { Maurograd.randn(*shape).data }
  a, b, flags =
    case label
    when :conv2d_saving, :conv2d then [random.call(fields, field), random.call(out, field), [false, true]]
    when :conv_transpose2d then [random.call(fields, out), random.call(out, field), [false, false]]
    else [random.call(fields, out), random.call(fields, field), [true, false]]
    end
  product = time_alone.call { Maurograd::CPU.matmul(a, b, *flags) }
  im2col = "-"
  if label == :conv2d_saving
    images = random.call(*shapes[0])
    stride, padding = LENET_WINDOWS.fetch(shapes[1])
    im2col = format("%.3f", time_alone.call { Maurograd::CPU.im2col(images, shapes[1][2..], stride, padding) })
  end
  puts format("%-26s %9.3f %8.3f %8s  %s", label, ms, product, im2col, shapes.first(2).map { |s| s.join("x") }.join(", "))
end
