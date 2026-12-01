# Lists the public methods in lib/ (as YARD documents them, without those
# marked @private) that have no signature in sig/, and exits with status 1
# if there are any. Methods that come from an interface a class includes or
# a module extends count as declared. `bake signatures` runs it.
#
#   ruby script/signature_coverage.rb [lib_dir] [sig_dir]

require "rbs"
require "yard"

lib_dir, sig_dir = ARGV.fetch(0, "lib"), ARGV.fetch(1, "sig")

loader = RBS::EnvironmentLoader.new
loader.add(path: Pathname(sig_dir))
extra = ENV.fetch("SIGNATURE_COVERAGE_SIG_PATH", "").split(File::PATH_SEPARATOR)
extra.each { |dir| loader.add(path: Pathname(dir)) }
env = RBS::Environment.from_loader(loader).resolve_type_names
builder = RBS::DefinitionBuilder.new(env: env)

YARD::Registry.clear
YARD::Logger.instance.level = Logger::ERROR
YARD.parse(Dir[File.join(lib_dir, "**", "*.rb")])

definitions = {}
definition = lambda do |path, scope|
  definitions[[path, scope]] ||= begin
    type_name = RBS::TypeName.parse("::#{path}")
    if env.module_name?(type_name)
      (scope == :class) ? builder.build_singleton(type_name) : builder.build_instance(type_name)
    end
  end
end

missing = YARD::Registry.all(:method).filter_map do |m|
  next if m.visibility != :public || m.has_tag?(:private)

  found = definition.call(m.namespace.path, m.scope)
  "#{m.path} (#{m.file}:#{m.line})" unless found&.methods&.key?(m.name.to_sym)
end

if missing.empty?
  puts "Every public method has a signature."
else
  puts "#{missing.size} public methods without a signature:", missing.sort.map { |line| "  #{line}" }
  exit 1
end
