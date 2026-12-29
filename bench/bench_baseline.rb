# Baseline timings of Maurograd as a whole, to compare against while its
# internals change: per-op eager overhead, and whole training steps of
# small and mid-sized networks, on every available backend. The workloads
# are in workloads.rb. To compare two versions reliably (alternating runs,
# a confidence interval), use ab.rb instead.
#
#   bundle exec ruby bench/bench_baseline.rb
#
# Environment variables:
#
#   BACKENDS=cpu,mlx   the backends to time (default: cpu, plus mlx if it loads)
#   ONLY=ops,mlp       the workloads to run (default: all of ops, ops_fwd,
#                      mlp, lenet, toy2d, toy2d_sample, unet)
#   DGM=path/to/lib    maurograd-dgm's lib/ folder, for toy2d, toy2d_sample
#                      and unet (default: ../maurograd-dgm/lib, skipped if missing)
#   STEPS=1            the timed steps of every workload (default: the
#                      workload's own)
#   COMPILE=1          run the workloads compiled (Maurograd.compile)
#   OUT=file.json      also write the results there, as JSON
#
# Each result is the median of the workload's timed steps, in ms; for ops
# and ops_fwd, also per op, in microseconds.

$LOAD_PATH.unshift(File.expand_path("../lib", __dir__))
require "maurograd"
require "json"
require "time"
require_relative "workloads"

backends =
  if ENV["BACKENDS"]
    ENV["BACKENDS"].split(",").map(&:to_sym)
  else
    begin
      Maurograd::Backends.fetch(:mlx)
      %i[cpu mlx]
    rescue LoadError
      %i[cpu]
    end
  end

workloads = ENV.fetch("ONLY", BenchWorkloads::CATALOG.keys.join(",")).split(",")
if workloads.any? { |w| BenchWorkloads::CATALOG.fetch(w)[1] } && !BenchWorkloads.load_dgm
  skipped = workloads.select { |w| BenchWorkloads::CATALOG[w][1] }
  warn "#{skipped.join(", ")}: skipped, maurograd-dgm not found (set DGM=path/to/maurograd-dgm/lib)"
  workloads -= skipped
end

compile = ENV["COMPILE"] == "1"
git = `git -C #{__dir__} rev-parse --short HEAD 2>/dev/null`.strip
results = {git: git, ruby: RUBY_DESCRIPTION, time: Time.now.utc.iso8601, compiled: compile, results: {}}

workloads.each do |name|
  steps = Integer(ENV.fetch("STEPS", BenchWorkloads::CATALOG.fetch(name)[3]))
  warmup = BenchWorkloads.warmup(name, compile)
  backends.each do |backend|
    # The MLX backend is fast enough for more steps of the slow workloads.
    steps *= 3 if backend == :mlx && steps < 10 && !ENV["STEPS"]
    times = BenchWorkloads.time_steps(BenchWorkloads.step(name, backend, compile: compile), warmup: warmup, steps: steps).sort
    r = {step_ms: times[times.size / 2]}
    r[:us_per_op] = r[:step_ms] * 1000.0 / 301 if name.start_with?("ops")
    results[:results]["#{name}/#{backend}"] = r
    puts format("%-20s %s", "#{name}/#{backend}", r.map { |k, v| "#{k}=#{v.round(2)}" }.join("  "))
  end
end

File.write(ENV["OUT"], JSON.pretty_generate(results)) if ENV["OUT"]
