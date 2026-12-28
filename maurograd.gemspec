# frozen_string_literal: true

require_relative "lib/maurograd/version"

Gem::Specification.new do |spec|
  spec.name = "maurograd"
  spec.version = Maurograd::VERSION
  spec.authors = ["Mauro Tortonesi"]
  spec.email = ["mauro.tortonesi@unife.it"]

  spec.summary = "A didactic tensor autograd framework for Ruby, with CNN support."
  spec.description = <<~DESC
    Maurograd is a tensor-based automatic differentiation framework for
    Ruby, written to be read end to end. Tensors and the autograd engine are
    plain Ruby; the math runs on a pluggable backend. The default CPU
    backend is a C extension with its own N-dimensional arrays and kernels
    (BLAS and LAPACK from Apple's Accelerate on macOS, OpenBLAS
    elsewhere). Includes SGD with momentum, Adam, Dropout and BatchNorm.
    GPU backends are available separately, for Apple Silicon in the
    maurograd-mlx gem and for NVIDIA GPUs in the maurograd-cuda gem.
  DESC
  spec.homepage = "https://github.com/mtortonesi/maurograd"
  spec.license = "MIT"
  spec.required_ruby_version = ">= 3.3"

  spec.metadata["source_code_uri"] = spec.homepage
  spec.metadata["bug_tracker_uri"] = "#{spec.homepage}/issues"
  spec.metadata["changelog_uri"] = "#{spec.homepage}/blob/main/CHANGELOG.md"
  spec.metadata["rubygems_mfa_required"] = "true"

  # An explicit allowlist, so development files (Gemfile, bake.rb, test/,
  # bench/, config/, ...) never end up in the gem. The MLX and CUDA backends
  # and their extensions, with their signatures, ship in maurograd-mlx and
  # maurograd-cuda (see their gemspecs).
  spec.files = Dir.chdir(__dir__) do
    `git ls-files -z`.split("\x0").select do |f|
      next false if %w[lib/maurograd/backends/mlx.rb lib/maurograd/backends/mlx_compiled.rb lib/maurograd-mlx.rb].include?(f)
      next false if f.start_with?("lib/maurograd/cuda/") || %w[lib/maurograd/backends/cuda.rb lib/maurograd-cuda.rb].include?(f)

      f.start_with?("lib/", "ext/maurograd_cpu/", "examples/") ||
        %w[sig/maurograd.rbs sig/maurograd_ir.rbs sig/maurograd_eager.rbs README.md LICENSE CHANGELOG.md].include?(f)
    end
  end

  spec.require_paths = ["lib"]
  spec.extensions = ["ext/maurograd_cpu/extconf.rb"]

  # Numo is only for the tests, which check the kernels against it, and
  # for programs that convert to and from it (Tensor#to_numo).
  spec.add_development_dependency "numo-narray-alt", "~> 0.12.1"
  spec.add_development_dependency "numo-linalg-alt", "~> 0.11.0"
  spec.add_development_dependency "sus", "~> 0.35.0"
end
