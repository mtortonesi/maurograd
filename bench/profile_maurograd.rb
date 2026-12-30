# Where the time of a compiled training step goes, kernel by kernel.
#
#   bundle exec ruby bench/profile_maurograd.rb mlp|lenet|resnet20|resnet56 cpu|cuda [STEPS]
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
# Last, for LeNet on the CPU, what the convolutions' matrix products take alone: the
# rest is copying and allocating memory.
#
# Data and weights are random: nothing to download or prepare.
require_relative "threads"
$LOAD_PATH.unshift(File.expand_path("../lib", __dir__))
require "maurograd"
require_relative "mnist/models"
require_relative "cifar10/model"

PROFILED = MODELS.merge("resnet20" => -> { ResNet.new(20) }, "resnet56" => -> { ResNet.new(56) }).freeze
INPUTS = {"mlp" => [784], "lenet" => [1, 28, 28], "resnet20" => [3, 32, 32], "resnet56" => [3, 32, 32]}.freeze

name, device, steps = ARGV
abort "usage: profile_maurograd.rb #{PROFILED.keys.join("|")} cpu|cuda [STEPS]" unless PROFILED.key?(name) && %w[cpu cuda].include?(device)
device = device.to_sym
steps = Integer(steps || 200)
begin
  Maurograd.backend = device
rescue LoadError, ArgumentError => e
  abort e.message
end
WAIT = (device == :cuda) ? -> { Maurograd::CUDA.synchronize } : -> {}

def now = Process.clock_gettime(Process::CLOCK_MONOTONIC) * 1000.0

def median(xs)
  s = xs.sort
  (s[(s.size - 1) / 2] + s[s.size / 2]) / 2.0
end

# A training step on one batch of 128, compiled or not.
def training_step(name, compiled)
  Maurograd.seed!(1)
  model = PROFILED.fetch(name).call
  model.to(Maurograd.backend)
  model.train
  optimizer =
    case name
    when "mlp" then Maurograd::Optim::Adam.new(model.parameters, lr: 1e-3)
    when "lenet" then Maurograd::Optim::SGD.new(model.parameters, lr: 0.01)
    else Maurograd::Optim::SGD.new(model.parameters, lr: 0.01, momentum: 0.9, weight_decay: 5e-4)
    end
  x = Maurograd.randn(128, *INPUTS[name])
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

launch_column = ->(ms) { (device == :cuda) ? format("%.3f", ms) : "-" }
kinds = alone.zip(launched).group_by { |(label, *), _| label.to_s.start_with?("fused") ? "fused" : label }
  .map { |label, calls| [label, calls.size, calls.sum { |a, _| a.last }, calls.sum { |_, l| l.last }] }
puts "\nKinds of kernels                    ms       %     launch  calls"
kinds.sort_by { |row| -row[2] }.each do |label, calls, ms, launch|
  puts format("%-32s %7.3f %6.1f%% %9s %6d", label, ms, 100 * ms / total, launch_column.call(launch), calls)
end

rows = alone.zip(launched).group_by { |(label, shapes, _), _| [label, shapes] }
  .map { |(label, shapes), calls| [label, shapes, calls.size, calls.sum { |a, _| a.last }, calls.sum { |_, l| l.last }] }
  .sort_by { |row| -row[3] }
shown = 24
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

exit unless device == :cpu && name == "lenet"

# A convolution is a product of the weights and a copy of x; its gradients
# are products of the same sizes. They go through the images in tiles, as
# many as fit in 1 MB of that copy, or make 256 output positions
# (TILE_BYTES and TILE_COLUMNS in ext/maurograd_cpu/nn.c).
puts "\nConvolutions, ms                 all  product     rest"
time_alone = lambda do |&code|
  median(Array.new(steps / 2) do
    start = now
    code.call
    now - start
  end)
end
rows.each do |label, shapes, calls, ms|
  next unless label.to_s.start_with?("conv")

  # The outputs' shape, or their gradient's, and the weights'.
  outputs, w =
    case label
    when :conv2d_saving, :conv2d
      _, w = shapes
      [rows.find { |l, s, *| l.to_s.start_with?("fused") && s.first[1] == w[0] && s.first.size == 4 }[1].first, w]
    when :conv_transpose2d then shapes.first(2)
    else
      g = shapes[-1]
      [g, rows.find { |l, s, *| l == :conv2d_saving && s[1][0] == g[1] }[1][1]]
    end
  images, out, height, width = outputs
  field = w[1..].reduce(:*)
  size = height * width
  tile = [(1 << 20) / (4 * field * size), 256.ceildiv(size)].max.clamp(1, images)
  positions = tile * size
  random = ->(*shape) { Maurograd.randn(*shape).data }
  a, b, flags =
    case label
    when :conv2d_saving, :conv2d then [random.call(out, field), random.call(field, positions), [false, false]]
    when :conv_transpose2d then [random.call(out, field), random.call(out, positions), [true, false]]
    else [random.call(out, positions), random.call(field, positions), [false, true]]
    end
  product = time_alone.call { Maurograd::CPU.matmul(a, b, *flags) } * calls * images / tile
  puts format("%-26s %9.3f %8.3f %8.3f  %s", label, ms, product, ms - product, shapes.first(2).map { |s| s.join("x") }.join(", "))
end
