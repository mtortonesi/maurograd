# One run for ab.rb: times a workload (see workloads.rb) on the Maurograd
# in another source tree, in a fresh process, and prints the step times as
# JSON, with the Maurograd files and native extensions the process loaded,
# so that ab.rb can check they all came from that tree.
#
#   ruby bench/ab_worker.rb ROOT WORKLOAD BACKEND WARMUP STEPS

require "json"

root, name, backend, warmup, steps = ARGV
abort "usage: ab_worker.rb ROOT WORKLOAD BACKEND WARMUP STEPS" unless steps

$LOAD_PATH.unshift(File.join(root, "lib"))
require "maurograd"
require_relative "workloads"

if BenchWorkloads::CATALOG.fetch(name)[1] && !BenchWorkloads.load_dgm
  abort "#{name} needs maurograd-dgm (set DGM=path/to/maurograd-dgm/lib)"
end

step = BenchWorkloads.step(name, backend.to_sym)
times = BenchWorkloads.time_steps(step, warmup: Integer(warmup), steps: Integer(steps))

# Maurograd's own files (lib/maurograd*, its native extensions), not
# maurograd-dgm's or this folder's.
dgm = ENV.fetch("DGM", File.expand_path("../../maurograd-dgm/lib", __dir__))
dgm = File.exist?(dgm) ? File.realpath(dgm) : nil
loaded = $LOADED_FEATURES.grep(%r{/lib/maurograd[/.]|maurograd_(ext|mlx)\.(bundle|so)\z}).map { |f| File.realpath(f) }
loaded.reject! { |f| dgm && f.start_with?("#{dgm}/") }
puts JSON.generate(times: times, loaded: loaded)
