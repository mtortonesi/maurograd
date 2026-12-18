# Add lib folder to the Ruby LOAD_PATH
base_directory = ::File.expand_path("..", __dir__)
$LOAD_PATH.unshift(::File.join(base_directory, "lib"))

# Load main file of the framework
require "maurograd"

# The tests check results against Numo (a development dependency only).
require "numo/narray"
require "numo/linalg"

# Check every eager kernel result against its inferred type (see
# Maurograd::Eager.check?).
Maurograd::Eager.check = true

# Test fixtures (shared helpers such as GradCheck), outside test/ so that
# sus doesn't load them as tests.
$LOAD_PATH.unshift(::File.join(base_directory, "fixtures"))

# numo(x), cpu(x), numo_dtype(a) in every test.
require "numo_interop"
