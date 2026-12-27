# Entry point of the maurograd-cuda gem (what `require "maurograd-cuda"` and
# Bundler's automatic require load): Maurograd itself plus the CUDA backend.
#
# Requiring it is optional: Maurograd loads the backend by itself the first
# time it is asked for (Maurograd.backend = :cuda, MAUROGRAD_BACKEND=cuda,
# tensor.to(:cuda)), as long as this gem is installed.
require "maurograd"
require "maurograd/backends/cuda"
