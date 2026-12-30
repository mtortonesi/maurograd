# Trains the same model on MNIST with Maurograd, torch-rb and PyTorch, checks
# that they learn the same thing, and only then compares their times.
#
#   bundle exec ruby bench/mnist/prepare.rb     # once
#   bundle exec ruby bench/mnist/compare.rb [--models mlp,lenet] [options]
#
# For the options and what is compared, see ../compare_training.rb.
DIRECTORY = __dir__
MODELS = %w[mlp lenet].freeze
DEFAULT_MODELS = MODELS
FIRST_TOLERANCES = ([1e-5] * 10).freeze
EPOCH_TOLERANCE = 0.1
ACCURACY_TOLERANCE = 0.75
require_relative "../compare_training"
