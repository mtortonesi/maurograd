# Project-level bake tasks (https://bake.ioquatix.com/).
#
# `bake test` is provided by the bake-test gem and auto-detects sus - no
# task needed here for that. This file only adds what's specific to this
# project: building the native extension, and a `ci` task that does both
# in the order a fresh checkout actually needs.

ROOT = File.expand_path(__dir__)
BUILD_EXT = File.join(ROOT, "bin", "build_ext")

# Build the native extensions (bin/build_ext: extconf.rb + make).
def build_ext
  run_build_ext("build")
end

# Remove native extension build artifacts.
def clean_ext
  run_build_ext("clean")
end

# Clean and rebuild the native extension from scratch.
def rebuild_ext
  run_build_ext("rebuild")
end

# Build the extension, then run the full test suite - what CI runs.
def ci
  build_ext
  system("bundle", "exec", "sus", exception: true)
end

# Build the maurograd, maurograd-mlx and maurograd-cuda gems into pkg/ (what
# gets pushed to rubygems.org: `gem push pkg/maurograd-<version>.gem`, and
# the same for the others). Gems are built from the files git tracks, so
# commit first. Needs neither mlx-c nor the CUDA toolkit: the extensions
# are built when the gems are installed.
def package
  require "fileutils"
  FileUtils.mkdir_p(File.join(ROOT, "pkg"))
  %w[maurograd maurograd-mlx maurograd-cuda].each do |name|
    Dir.chdir(ROOT) do
      system("gem", "build", "#{name}.gemspec", "--output", File.join("pkg", "#{name}-#{gem_version}.gem"), exception: true)
    end
  end
end

# Check code style with Standard (see .standard.yml for the couple of
# exceptions we actually need).
def lint
  system("bundle", "exec", "standardrb", exception: true)
end

# Auto-correct what Standard can fix safely.
def lint_fix
  system("bundle", "exec", "standardrb", "--fix", exception: true)
end

# Check that every public object in lib/ has YARD documentation, and that
# YARD finds nothing to warn about (e.g. a link it can't resolve).
def documentation
  require "open3"
  output, status = Open3.capture2e("bundle", "exec", "yard", "stats", "--list-undoc", chdir: ROOT)
  puts output
  return if status.success? && output.include?("100.00% documented") && !output.include?("[warn]")

  raise "the documentation is incomplete, or YARD warned (see above)"
end

# Check that the signatures in sig/ are well-formed, and that every public
# method in lib/ has one (see script/signature_coverage.rb).
def signatures
  system("bundle", "exec", "rbs", "-I", "sig", "validate", exception: true, chdir: ROOT)
  system("bundle", "exec", "ruby", "script/signature_coverage.rb", exception: true, chdir: ROOT)
end

# Run the test suite with the signatures checked at runtime: every call to
# a method they declare must match its types (see script/rbs_test_setup.rb).
def signatures_test
  env = {"RBS_TEST_TARGET" => "Maurograd::*", "RBS_TEST_OPT" => "-I sig", "RBS_TEST_LOGLEVEL" => "error"}
  system(env, "bundle", "exec", "ruby", "-r", "bundler/setup", "-r", "./script/rbs_test_setup", "-S", "sus", exception: true, chdir: ROOT)
end

# Check that Maurograd's benchmarks still run, with as few steps as they
# take: their times mean nothing here. The torch-rb and PyTorch ones aren't
# run, nor, without a maurograd-dgm checkout, the workloads that need it.
def benchmarks
  ruby = ->(env, *command) { system(env, "bundle", "exec", "ruby", *command, exception: true, chdir: ROOT) }
  ruby.call({"ITERS" => "1", "WARMUP" => "1"}, "bench/bench_maurograd_conv.rb")
  ruby.call({"STEPS" => "1"}, "bench/bench_baseline.rb")
  ruby.call({"STEPS" => "1", "COMPILE" => "1"}, "bench/bench_baseline.rb")
  ruby.call({}, "bench/ab.rb", "--base", "worktree", "--compile", "head", "--only", "ops", "--rounds", "3", "--steps", "1")
end

# Run the test suite on TruffleRuby, once with each of the CPU and Ruby
# backends as the default. Builds the extensions for TruffleRuby under
# tmp/truffleruby/ (the CRuby builds in ext/ are left alone; MLX and CUDA
# only where mlx-c and the CUDA toolkit are installed). Numo doesn't build
# on TruffleRuby, so the tests that use it skip; those that compare the
# backends with each other run.
#
# TruffleRuby needs the sus gem (`gem install sus` with it).
#
# Runs it without its JIT's argument type speculation, which gives wrong
# values now and then: https://github.com/truffleruby/truffleruby/issues/4649
#
# @parameter ruby [String] TruffleRuby's ruby executable (default: $TRUFFLERUBY, else `truffleruby`).
def test_truffleruby(ruby: ENV.fetch("TRUFFLERUBY", "truffleruby"))
  require "open3"
  require "fileutils"

  # Without this bundle's environment (CRuby's gems and Gemfile).
  clean = defined?(Bundler) ? Bundler.unbundled_env : ENV.to_h
  run = ->(*command, env: {}, **options) { system(clean.merge(env), *command, unsetenv_others: true, **options) }

  engine = begin
    Open3.capture2(clean, ruby, "-e", "print RUBY_ENGINE", unsetenv_others: true).first
  rescue SystemCallError
    nil
  end
  raise "#{ruby} is not TruffleRuby (give its ruby executable: bake test_truffleruby ruby=PATH)" unless engine == "truffleruby"
  raise "TruffleRuby needs the sus gem: #{File.join(File.dirname(ruby), "gem")} install sus" unless run.call(ruby, "-e", "gem 'sus'", err: File::NULL)

  optional = {"maurograd_mlx" => "mlx-c", "maurograd_cuda" => "the CUDA toolkit"}
  load_path = ["maurograd_cpu", *optional.keys].filter_map do |name|
    dir = File.join(ROOT, "tmp", "truffleruby", name)
    FileUtils.mkdir_p(dir)
    built = run.call(ruby, File.join(ROOT, "ext", name, "extconf.rb"), chdir: dir, out: File::NULL) && run.call("make", chdir: dir, out: File::NULL)
    raise "building #{name} for TruffleRuby failed (see #{dir}/mkmf.log)" unless built || optional.key?(name)

    puts "[test_truffleruby] #{name}: not built (optional; needs #{optional[name]})" unless built
    dir if built
  end

  # In the environment, for the Rubies that tests start too.
  options = [clean["TRUFFLERUBYOPT"], "--experimental-options --engine.ArgumentTypeSpeculation=false"].compact.join(" ")
  options = clean["TRUFFLERUBYOPT"] unless run.call(ruby, "-e", "", env: {"TRUFFLERUBYOPT" => options}, out: File::NULL, err: File::NULL)
  puts "[test_truffleruby] TRUFFLERUBYOPT=#{options}"

  %w[cpu ruby].each do |backend|
    puts "[test_truffleruby] default backend :#{backend}"
    env = {"MAUROGRAD_BACKEND" => backend, "RUBYLIB" => load_path.join(File::PATH_SEPARATOR), "TRUFFLERUBYOPT" => options}
    run.call(ruby, "-e", "load Gem.bin_path('sus', 'sus')", env: env, chdir: ROOT, exception: true)
  end
end

private

def gem_version
  require_relative "lib/maurograd/version"
  Maurograd::VERSION
end

def run_build_ext(subcommand)
  system(BUILD_EXT, subcommand, exception: true)
end
