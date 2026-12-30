# Trains the same residual network on CIFAR-10 with Maurograd, torch-rb and
# PyTorch, checks that they learn the same thing, and only then compares
# their times.
#
#   bundle exec ruby bench/cifar10/prepare.rb     # once
#   bundle exec ruby bench/cifar10/compare.rb [--models resnet20,resnet56] [options]
#
# For the options and what is compared, see ../compare_training.rb.
DIRECTORY = __dir__
MODELS = %w[resnet20 resnet56].freeze
DEFAULT_MODELS = %w[resnet20].freeze
# In this network rounding errors grow faster than in MNIST's: only the
# first losses can be compared, and the rest varies more from run to run.
# The norm of the final weights shows what the losses don't: without weight
# decay ResNet-20's is 7% larger, and its losses and accuracy pass.
FIRST_TOLERANCES = [1e-5, 1e-4, 5e-3].freeze
EPOCH_TOLERANCE = 0.1
ACCURACY_TOLERANCE = 3.0
WEIGHT_NORM_TOLERANCE = 0.02
require_relative "../compare_training"
