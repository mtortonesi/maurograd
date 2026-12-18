# Add lib folder to the Ruby LOAD_PATH
base_directory = ::File.expand_path("..", __dir__)
$LOAD_PATH.unshift(::File.join(base_directory, "lib"))

# Load main file of the framework
require "maurograd"

# The tests check results against Numo (a development dependency only).
# On TruffleRuby, where Numo doesn't build, the tests that use it skip and
# the rest run (see fixtures/numo_interop.rb); elsewhere it is required, so
# that a missing Numo can't pass as skipped tests.
begin
  require "numo/narray"
  require "numo/linalg"
rescue LoadError
  raise unless RUBY_ENGINE == "truffleruby"
end

# Check every eager kernel result against its inferred type (see
# Maurograd::Eager.check?).
Maurograd::Eager.check = true

# Test fixtures (shared helpers such as GradCheck), outside test/ so that
# sus doesn't load them as tests.
$LOAD_PATH.unshift(::File.join(base_directory, "fixtures"))

# numo(x), cpu(x), numo_dtype(a) in every test.
require "numo_interop"

# host_array(values, shape, dtype), host_values(x), rel_err(got, want) in
# every test, without Numo.
require "host_arrays"
