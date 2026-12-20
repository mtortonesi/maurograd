# Compares the speed of two versions of Maurograd (two commits, or a commit
# and the working tree) on the workloads of workloads.rb, and says whether
# the second is within a slowdown budget of the first.
#
#   bundle exec ruby bench/ab.rb [options]
#
#   --base REF        the version to compare against (default: HEAD)
#   --head REF        the version to judge (default: the working tree,
#                     which either option also names as "worktree")
#   --compile SIDES   run the workloads compiled (Maurograd.compile) on
#                     base, head or both (default: neither)
#   --only a,b        workloads (default: ops,mlp,lenet,toy2d,toy2d_sample)
#   --backends a,b    backends (default: cpu)
#   --rounds N        runs of each workload per version (default: 10)
#   --steps N         timed steps per run (default: the workload's)
#   --budget F        the allowed slowdown, as a fraction (default: 0.10)
#   --out FILE        also write every time and the verdicts as JSON
#
# How it measures:
#
# - Each version is a source tree of its own: the working tree, or a commit
#   exported with git archive into tmp/ab/<sha> (kept for later runs), with
#   its native extensions built there. Every run is a fresh process that
#   loads Maurograd from that tree; it reports the files it loaded, and the
#   comparison stops if any came from another tree (so a version can't
#   silently run with the other's C extension).
# - Rounds alternate the versions, in a random (seeded) order each round, so
#   that slow drifts of the machine (heat, background work) hit both alike.
# - A run's time is the median of its steps, after warm-up steps. The
#   head / base ratio is taken per round (paired runs), and the result is
#   the median of those ratios, with a 95% bootstrap confidence interval.
# - Verdict, with the budget b: "within" if the interval's upper end is at
#   most 1 + b; "OVER" if its lower end is above 1 + b; otherwise "unclear"
#   (rerun with more rounds). The exit status is 1 if any is OVER.
#
# Every version must have the API the workloads use (see workloads.rb):
# anything since 0.3.0 does, and Maurograd.compile, to run them compiled.
# The two sides may be the same version, one of them compiled:
#
#   bundle exec ruby bench/ab.rb --base worktree --compile head
#
# says whether the compiled steps are within the budget of eager ones. maurograd-dgm (DGM=path/to/its/lib, default
# ../maurograd-dgm/lib) is the same for both versions.

require "json"
require "open3"
require "optparse"
require "fileutils"
require "rbconfig"
require_relative "workloads"

ROOT = File.realpath(File.expand_path("..", __dir__))
WORKTREE = "working tree"

options = {base: "HEAD", head: WORKTREE, compile: [], only: %w[ops mlp lenet toy2d toy2d_sample], backends: %w[cpu],
           rounds: 10, steps: nil, budget: 0.10, out: nil}
OptionParser.new do |o|
  o.banner = "usage: bundle exec ruby bench/ab.rb [options]"
  o.on("--base REF") { |v| options[:base] = v }
  o.on("--head REF") { |v| options[:head] = v }
  o.on("--compile SIDES", %w[base head both]) { |v| options[:compile] = (v == "both") ? %i[base head] : [v.to_sym] }
  o.on("--only LIST", Array) { |v| options[:only] = v }
  o.on("--backends LIST", Array) { |v| options[:backends] = v }
  o.on("--rounds N", Integer) { |v| options[:rounds] = v }
  o.on("--steps N", Integer) { |v| options[:steps] = v }
  o.on("--budget F", Float) { |v| options[:budget] = v }
  o.on("--out FILE") { |v| options[:out] = v }
end.parse!

unknown = options[:only] - BenchWorkloads::CATALOG.keys
abort "unknown workloads: #{unknown.join(", ")} (#{BenchWorkloads::CATALOG.keys.join(", ")})" unless unknown.empty?
abort "--rounds must be at least 3" if options[:rounds] < 3
%i[base head].each { |side| options[side] = WORKTREE if options[side] == "worktree" }

def git(*args)
  out, status = Open3.capture2e("git", "-C", ROOT, *args)
  abort "git #{args.join(" ")} failed:\n#{out}" unless status.success?
  out.strip
end

def build(dir)
  out, status = Open3.capture2e(File.join(dir, "bin", "build_ext"), "build")
  abort "building the extensions in #{dir} failed:\n#{out}" unless status.success?
end

# [label, source tree] of a version, the tree exported and built if needed.
def prepare(ref)
  if ref == WORKTREE
    build(ROOT)
    dirty = git("status", "--porcelain", "--untracked-files=no").empty? ? "" : ", with changes"
    return ["working tree (#{git("rev-parse", "--short", "HEAD")}#{dirty})", ROOT]
  end

  sha = git("rev-parse", "--verify", "#{ref}^{commit}")
  dir = File.join(ROOT, "tmp", "ab", sha)
  unless File.exist?(File.join(dir, ".built"))
    warn "exporting and building #{ref} (#{sha[0, 7]}) in #{dir}"
    FileUtils.rm_rf(dir)
    FileUtils.mkdir_p(dir)
    _, err, status = Open3.capture3("git -C #{ROOT} archive #{sha} | tar -x -C #{dir}")
    abort "exporting #{ref} failed:\n#{err}" unless status.success?
    build(dir)
    FileUtils.touch(File.join(dir, ".built"))
  end
  ["#{ref} (#{sha[0, 7]})", File.realpath(dir)]
end

# The step times (ms) of one run, in a fresh process on the given tree.
def run(tree, workload, backend, warmup, steps, compile)
  worker = File.join(__dir__, "ab_worker.rb")
  mode = compile ? "compiled" : "eager"
  out, err, status = Open3.capture3(RbConfig.ruby, worker, tree, workload, backend, warmup.to_s, steps.to_s, mode)
  abort "#{workload}/#{backend} on #{tree} failed:\n#{err}" unless status.success?

  result = JSON.parse(out.lines.last)
  # Bundler reads this repo's gemspec, which loads its version.rb (only
  # Maurograd::VERSION): the one file of another tree a run may have.
  foreign = result["loaded"].reject { |f| f.start_with?("#{tree}/") || f == File.join(ROOT, "lib", "maurograd", "version.rb") }
  abort "#{workload}/#{backend} on #{tree} loaded files of another tree:\n#{foreign.join("\n")}" unless foreign.empty?
  result["times"]
end

def median(xs) = quantile(xs, 0.5)

def quantile(xs, q)
  s = xs.sort
  pos = q * (s.size - 1)
  lo = s[pos.floor]
  hi = s[pos.ceil]
  lo + ((hi - lo) * (pos - pos.floor))
end

# 95% bootstrap interval of the median of xs.
def median_interval(xs, rng, resamples: 4000)
  medians = Array.new(resamples) { median(Array.new(xs.size) { xs[rng.rand(xs.size)] }) }
  [quantile(medians, 0.025), quantile(medians, 0.975)]
end

if options[:only].any? { |w| BenchWorkloads::CATALOG[w][1] } && !BenchWorkloads.load_dgm
  abort "#{options[:only].select { |w| BenchWorkloads::CATALOG[w][1] }.join(", ")} need maurograd-dgm (set DGM=path/to/maurograd-dgm/lib)"
end

base_label, base_tree = prepare(options[:base])
head_label, head_tree = prepare(options[:head])
base_label += ", compiled" if options[:compile].include?(:base)
head_label += ", compiled" if options[:compile].include?(:head)
abort "base and head are the same" if base_label == head_label
puts "base: #{base_label}\nhead: #{head_label}"
puts "#{options[:rounds]} rounds; budget: #{(options[:budget] * 100).round(1)}% slower at most"

rng = Random.new(1)
cases = options[:only].product(options[:backends])
runs = cases.to_h { |c| [c, {base: [], head: []}] }
trees = {base: base_tree, head: head_tree}

options[:rounds].times do |round|
  cases.each do |workload, backend|
    steps = options[:steps] || BenchWorkloads::CATALOG.fetch(workload)[3]
    %i[base head].shuffle(random: rng).each do |side|
      compile = options[:compile].include?(side)
      warmup = BenchWorkloads.warmup(workload, compile)
      runs[[workload, backend]][side] << run(trees[side], workload, backend, warmup, steps, compile)
    end
  end
  warn "round #{round + 1}/#{options[:rounds]} done"
end

limit = 1 + options[:budget]
report = cases.map do |workload, backend|
  r = runs[[workload, backend]]
  base = r[:base].map { |times| median(times) }
  head = r[:head].map { |times| median(times) }
  ratios = head.zip(base).map { |h, b| h / b }
  lo, hi = median_interval(ratios, rng)
  verdict = if hi <= limit then "within"
  elsif lo > limit then "OVER"
  else
    "unclear"
  end
  {workload: workload, backend: backend, base_ms: base, head_ms: head, ratios: ratios,
   ratio: median(ratios), interval: [lo, hi], verdict: verdict}
end

fmt = ->(ms) { format("%.3f (%.3f-%.3f)", median(ms), quantile(ms, 0.25), quantile(ms, 0.75)) }
puts
row = "%-20s %-26s %-26s %-24s %s"
puts format(row, "workload", "base ms (IQR)", "head ms (IQR)", "head/base [95% CI]", "verdict")
report.each do |r|
  ratio = format("%.3f [%.3f, %.3f]", r[:ratio], *r[:interval])
  puts format(row, "#{r[:workload]}/#{r[:backend]}", fmt.call(r[:base_ms]), fmt.call(r[:head_ms]), ratio, r[:verdict])
end
puts "\nunclear: the interval straddles the budget; rerun with more --rounds." if report.any? { |r| r[:verdict] == "unclear" }

if options[:out]
  File.write(options[:out], JSON.pretty_generate(base: base_label, head: head_label, options: options, report: report, runs: runs.transform_keys { |k| k.join("/") }))
end
over = report.any? { |r| r[:verdict] == "OVER" }
exit(over ? 1 : 0)
