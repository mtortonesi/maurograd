# frozen_string_literal: true

source "https://rubygems.org"

# Development dependencies declared in the gemspec (numo-narray-alt and
# numo-linalg-alt, which the tests check kernels against, and sus). Named, because the repo also holds
# maurograd-mlx.gemspec; in a checkout, the MLX extension is built by
# bin/build_ext instead.
gemspec name: "maurograd"

# Task runner (see bake.rb). bake-test auto-detects and runs sus.
gem "bake", "~> 0.25.0"
gem "bake-test", "~> 0.3.0"

group :examples do
  gem "chunky_png", "~> 1.4"
  gem "erv", "~> 0.4.0"
  gem "csv", "~> 3.3"
end

group :bench do
  gem "torch-rb", "~> 0.27.0"
end

group :development do
  gem "irb", "~> 1.15"
  gem "debug", "~> 1.11"
  gem "stackprof", "~> 0.2.27"
  gem "standard", "~> 1.57.0"
  gem "yard", "~> 0.9"
  gem "rbs", "~> 4.2"
end
