# Checks the signatures in sig/ against the running code: loaded with
# `ruby -r`, it wraps every method the signatures declare under
# RBS_TEST_TARGET and checks the types of its arguments, block and return
# value on each call the test suite makes. `bake signatures_test` runs it.
#
# On top of rbs/test/setup, it:
#
# - skips calls that raise: the tests pass wrong arguments on purpose, to
#   check the errors maurograd raises, and those aren't signature errors;
# - collects the mismatches instead of raising the first, prints them at
#   exit, and exits with status 1 if there are any;
# - works around two RBS 4.2 limitations: Tester#install! asks a module
#   for its name with `klass.name`, which the backends override (CPU.name
#   is :cpu), and the hooks' table of operator names lacks `**`.

require "rbs"
require "rbs/test"

RBS::Test::Hook::OPERATORS[:**] ||= "starstar"

module RealModuleName
  def install!(klass, **)
    Thread.current[:rbs_real_name] = Module.instance_method(:name).bind_call(klass)
    super
  ensure
    Thread.current[:rbs_real_name] = nil
  end
end
RBS::Test::Tester.prepend(RealModuleName)

RBS::Factory.prepend(Module.new do
  def type_name(string)
    super((string.is_a?(Symbol) && Thread.current[:rbs_real_name]) || string)
  end
end)

# Mismatches, grouped by method and expected type: [calls, an example].
RBS_MISMATCHES = Hash.new { |h, k| h[k] = [0, nil] }

RBS::Test::Tester::MethodCallTester.prepend(Module.new do
  def call(receiver, trace)
    return if trace.method_call.exception?

    super
  rescue RBS::Test::Tester::TypeError => e
    e.errors.each do |error|
      message = RBS::Test::Errors.to_string(error)
      entry = RBS_MISMATCHES[message.sub(/ but (given|returns) .*/m, "")]
      entry[0] += 1
      entry[1] ||= message
    end
  end
end)

at_exit do
  if RBS_MISMATCHES.empty?
    warn "Signatures: no mismatches."
  else
    warn "\nSignatures: #{RBS_MISMATCHES.size} mismatches (calls, and an example):"
    RBS_MISMATCHES.sort_by { |_, (n, _)| -n }.each { |_, (n, example)| warn "#{n.to_s.rjust(7)}  #{example[0, 400]}" }
    exit!(1)
  end
end

require "rbs/test/setup"
