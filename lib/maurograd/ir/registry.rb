module Maurograd
  module IR
    # A table of op definitions, by name. IR.registry holds maurograd's ops;
    # tests may build their own.
    class Registry
      include Enumerable

      # Starts an empty registry.
      def initialize
        @ops = {}
      end

      # Adds an op definition.
      #
      # @param op [OpDef]
      # @return [OpDef] the op
      # @raise [ArgumentError] if an op with that name is already registered
      def register(op)
        raise ArgumentError, "op #{op.name} is already defined" if @ops.key?(op.name)

        @ops[op.name] = op
      end

      # Defines an op (see OpDef.define) and registers it.
      #
      # @param name [Symbol]
      # @yield the definition, run in an OpDef::DSL
      # @return [OpDef]
      def define(name, &block) = register(OpDef.define(name, registry: self, &block))

      # @param name [Symbol]
      # @return [OpDef]
      # @raise [KeyError] for an unknown op
      def fetch(name)
        @ops.fetch(name) { raise KeyError, "unknown op #{name.inspect}" }
      end

      # @param name [Symbol]
      # @return [OpDef, nil]
      def [](name) = @ops[name]

      # @param name [Symbol]
      # @return [Boolean]
      def key?(name) = @ops.key?(name)

      # @return [Array<Symbol>] the ops' names, in definition order
      def names = @ops.keys

      # @return [Integer] the number of ops
      def size = @ops.size

      # @yieldparam op [OpDef]
      # @return [Enumerator, self]
      def each(&block)
        return @ops.each_value unless block

        @ops.each_value(&block)
        self
      end
    end

    @registry = Registry.new

    class << self
      # @return [Registry] maurograd's ops
      attr_reader :registry

      # Defines one of maurograd's ops (see OpDef for the language).
      #
      # @param name [Symbol]
      # @yield the definition, run in an OpDef::DSL
      # @return [OpDef]
      # @raise [ArgumentError] for a name already defined, or a bad definition
      def define_op(name, &block) = registry.define(name, &block)
    end
  end
end
