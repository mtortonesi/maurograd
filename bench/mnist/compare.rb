# Trains the same model on MNIST with Maurograd, torch-rb and PyTorch, checks
# that they learn the same thing, and only then compares their times.
#
#   bundle exec ruby bench/mnist/prepare.rb     # once
#   bundle exec ruby bench/mnist/compare.rb [options]
#
#   --models a,b      mlp, lenet (default: both)
#   --devices a,b     cpu, mlx, mps, cuda (default: cpu)
#   --python A,B      Python interpreters with torch installed, one for each
#                     version of PyTorch to compare (default: none)
#   --epochs N        epochs per run (default: 3, at least 2)
#   --rounds N        runs of each program (default: 3)
#   --out FILE        also write every run as JSON, losses included
#
# Every run is a fresh process, on one CPU thread unless THREADS says
# otherwise, and each round runs the programs in a random order. Programs
# whose device isn't there are skipped.
#
# The time given is that of a training step, averaged over an epoch: the
# median over all runs, with the smallest and largest. The first epoch is
# left out, as it includes warming up and compiling; the last column is how
# much longer it took than the others, in milliseconds.
#
# The check, against the first program: the losses of the first steps are
# equal but for rounding, the average loss of each epoch is close, and so
# is the final accuracy. (Later losses can't be compared one by one:
# rounding errors grow as training goes on.) A program that fails it gets
# no time, and the exit status is 1.
require "json"
require "open3"
require "optparse"
require "rbconfig"

FIRST_STEPS = 10
FIRST_TOLERANCE = 1e-5 # relative, on each of the first losses
EPOCH_TOLERANCE = 0.1 # relative, on an epoch's average loss
ACCURACY_TOLERANCE = 0.75 # percentage points

options = {models: %w[mlp lenet], devices: %w[cpu], python: [], epochs: 3, rounds: 3, out: nil}
OptionParser.new do |o|
  o.banner = "usage: bundle exec ruby bench/mnist/compare.rb [options]"
  o.on("--models LIST", Array) { |v| options[:models] = v }
  o.on("--devices LIST", Array) { |v| options[:devices] = v }
  o.on("--python LIST", Array) { |v| options[:python] = v }
  o.on("--epochs N", Integer) { |v| options[:epochs] = v }
  o.on("--rounds N", Integer) { |v| options[:rounds] = v }
  o.on("--out FILE") { |v| options[:out] = v }
end.parse!
abort "--epochs must be at least 2" if options[:epochs] < 2
abort "--rounds must be at least 1" if options[:rounds] < 1
options[:python].each { |python| abort "#{python} is not an executable file" unless File.executable?(python) }
abort "run bench/mnist/prepare.rb first" unless File.exist?(File.expand_path("../../tmp/mnist/data.safetensors", __dir__))

programs = options[:devices].flat_map do |device|
  maurograd = %w[eager compiled].map { |mode| [RbConfig.ruby, "train_maurograd.rb", device, mode] }
  torchrb = [[RbConfig.ruby, "train_torchrb.rb", device, "eager"]]
  pytorch = options[:python].flat_map { |python| %w[eager compiled].map { |mode| [python, "train_pytorch.py", device, mode] } }
  case device
  when "mlx" then maurograd
  when "mps" then torchrb + pytorch
  else maurograd + torchrb + pytorch
  end
end

# One run: its result, or nil if the program can't run here.
def run(program, model, epochs)
  command, script, device, mode = program
  out, err, status = Open3.capture3(command, File.join(__dir__, script), model, device, mode, epochs.to_s)
  return JSON.parse(out.lines.last) if status.success?

  abort "#{script} #{model} #{device} #{mode} failed:\n#{err}" unless status.exitstatus == 3
  warn "skipped #{script} on #{device}: #{err.lines.first.to_s.strip}"
end

def median(xs)
  s = xs.sort
  (s[(s.size - 1) / 2] + s[s.size / 2]) / 2.0
end

def relative(a, b) = (a - b).abs / b.abs

def epoch_losses(run) = run["losses"].each_slice(run["steps"]).map { |l| l.sum / l.size }

# Why a run didn't learn what the reference did, or nil if it did.
def difference(run, reference)
  first = run["losses"].zip(reference["losses"]).first(FIRST_STEPS).map { |a, b| relative(a, b) }
  if (i = first.index { |d| !(d <= FIRST_TOLERANCE) })
    return format("step %d: loss %.6f, not %.6f", i + 1, run["losses"][i], reference["losses"][i])
  end
  epoch_losses(run).zip(epoch_losses(reference)).each_with_index do |(a, b), e|
    return format("epoch %d: average loss %.4f, not %.4f", e + 1, a, b) unless relative(a, b) <= EPOCH_TOLERANCE
  end
  a, b = run["accuracies"].last, reference["accuracies"].last
  format("accuracy %.2f%%, not %.2f%%", a, b) unless (a - b).abs <= ACCURACY_TOLERANCE
end

all = {}
failed = false
options[:models].each do |model|
  results = Hash.new { |h, k| h[k] = [] }
  left = programs.dup
  options[:rounds].times do |round|
    left.shuffle.each do |program|
      result = run(program, model, options[:epochs])
      result ? results[program] << result : left.delete(program)
    end
    warn "#{model}: round #{round + 1}/#{options[:rounds]} done"
  end
  ordered = programs.select { |p| results.key?(p) }.map { |p| results[p] }
  abort "no program could run" if ordered.empty?
  reference = ordered.first.first
  all[model] = ordered

  puts "\n#{model}: #{options[:epochs]} epochs, batches of 128, threads: #{reference["threads"]}"
  puts "framework".ljust(25) + "on".ljust(6) + "mode".ljust(9) + "ms per step (range)".rjust(25) + "loss".rjust(10) + "accuracy".rjust(10) + "1st epoch".rjust(12)
  ordered.each do |runs|
    r = runs.first
    name = format("%-24s %-5s %-9s", r["framework"], r["device"], r["mode"])
    if (problem = runs.filter_map { |x| difference(x, reference) }.first)
      failed = true
      puts "#{name} LEARNED SOMETHING ELSE: #{problem}"
      next
    end
    later = runs.flat_map { |x| x["seconds"].drop(1) }
    ms = later.map { |s| s * 1000.0 / r["steps"] }
    extra = (median(runs.map { |x| x["seconds"].first }) - median(later)) * 1000.0
    puts format("%s %24s %9.4f %8.2f%% %+8.0f ms", name, format("%.3f (%.3f-%.3f)", median(ms), *ms.minmax),
      median(runs.map { |x| epoch_losses(x).last }), median(runs.map { |x| x["accuracies"].last }), extra)
  end
end

File.write(options[:out], JSON.generate(all)) if options[:out]
exit 1 if failed
