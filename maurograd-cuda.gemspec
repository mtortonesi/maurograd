# frozen_string_literal: true

require_relative "lib/maurograd/version"

# The CUDA backend for Maurograd, as its own gem: it needs the CUDA toolkit
# and an NVIDIA GPU, so keeping it out of the main gem means that a missing
# toolkit can never break installing Maurograd itself.
#
# Released from the same repository and at the same version as maurograd.
Gem::Specification.new do |spec|
  spec.name = "maurograd-cuda"
  spec.version = Maurograd::VERSION
  spec.authors = ["Mauro Tortonesi"]
  spec.email = ["mauro.tortonesi@unife.it"]

  spec.summary = "NVIDIA GPU backend for Maurograd, on CUDA."
  spec.description = <<~DESC
    Adds a :cuda backend to Maurograd that runs tensors on NVIDIA GPUs, with
    kernels generated and compiled at runtime. Requires the CUDA toolkit (set
    CUDA_HOME if it isn't in /usr/local/cuda) before installing this gem.
    Select it with MAUROGRAD_BACKEND=cuda, Maurograd.backend = :cuda, or
    model.to(:cuda).
  DESC
  spec.homepage = "https://github.com/mtortonesi/maurograd"
  spec.license = "MIT"
  spec.required_ruby_version = ">= 3.3"

  spec.metadata["source_code_uri"] = spec.homepage
  spec.metadata["bug_tracker_uri"] = "#{spec.homepage}/issues"
  spec.metadata["changelog_uri"] = "#{spec.homepage}/blob/main/CHANGELOG.md"
  spec.metadata["rubygems_mfa_required"] = "true"

  spec.files = Dir.chdir(__dir__) do
    `git ls-files -z`.split("\x0").select do |f|
      f.start_with?("ext/maurograd_cuda/", "lib/maurograd/cuda/") ||
        %w[lib/maurograd/backends/cuda.rb lib/maurograd-cuda.rb sig/maurograd_cuda.rbs LICENSE].include?(f)
    end
  end

  spec.require_paths = ["lib"]
  spec.extensions = ["ext/maurograd_cuda/extconf.rb"]

  # Same minor version as maurograd: the backend interface is internal and
  # may change between minor releases before 1.0.
  major, minor, = Maurograd::VERSION.split(".")
  spec.add_dependency "maurograd", "~> #{major}.#{minor}.0"
end
