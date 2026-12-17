module Maurograd
  module IR
    # The definition of an op: what it takes (operands and attributes), what
    # it gives (result types, by inference), its traits, and the rules other
    # parts of maurograd apply to it (gradient, decomposition).
    #
    # Op definitions are written with IR.define_op, whose block runs in an
    # OpDef::DSL:
    #
    #   IR.define_op :reduce_sum do
    #     operands :x
    #     attribute :axes, :axes, default: nil       # nil: every axis
    #     attribute :keepdims, :boolean, default: false
    #     infer { |x, axes:, keepdims:| x.reduce(axes, keepdims: keepdims) }
    #   end
    #
    # Attributes are normalized before inference sees them (the :axes kind
    # turns nil, an Integer or negative axes into a sorted Array of
    # non-negative axes), so equal operations have equal attributes.
    #
    # Errors in operands or attributes raise ArgumentError, with a message
    # that starts with the op's name.
    class OpDef
      # The traits an op may have:
      # - elementwise: each result element depends on the operand elements
      #   at the same (broadcast) position only;
      # - broadcasting: operands broadcast against each other;
      # - commutative: operands can be swapped;
      # - extension: not a core op; a backend may lack a kernel for it, and
      #   then runs its decomposition;
      # - non_differentiable: no gradient flows through it;
      # - rng: draws random numbers, so it is never folded, deduplicated or
      #   reordered.
      TRAITS = %i[elementwise broadcasting commutative extension non_differentiable rng].freeze

      # The dtypes an op's operands may have: :any, or :float (FLOAT_DTYPES).
      DTYPE_CONSTRAINTS = %i[any float].freeze

      # An attribute's declaration: its kind (a key of ATTRIBUTE_KINDS) and
      # its default (REQUIRED if it has none).
      Attribute = Data.define(:kind, :default)

      # The default of an attribute that has none.
      REQUIRED = Object.new.freeze

      # How each kind of attribute is checked and normalized. Each lambda
      # takes the given value and the operands' types, and returns the
      # normalized value or raises ArgumentError. Axes count from the first
      # operand's rank.
      ATTRIBUTE_KINDS = {
        boolean: lambda do |value, _types|
          raise ArgumentError, "must be true or false, got #{value.inspect}" unless value == true || value == false

          value
        end,
        integer: lambda do |value, _types|
          raise ArgumentError, "must be an Integer, got #{value.inspect}" unless value.is_a?(Integer)

          value
        end,
        numeric: lambda do |value, _types|
          raise ArgumentError, "must be an Integer or a Float, got #{value.inspect}" unless value.is_a?(Integer) || value.is_a?(Float)

          value
        end,
        dtype: lambda do |value, _types|
          raise ArgumentError, "must be one of #{DTYPES.join(", ")}, got #{value.inspect}" unless DTYPES.include?(value)

          value
        end,
        shape: lambda do |value, _types|
          unless value.is_a?(Array) && value.all? { |d| d.is_a?(Integer) && d >= 0 }
            raise ArgumentError, "must be an Array of non-negative Integers, got #{value.inspect}"
          end

          value
        end,
        axis: lambda do |value, types|
          OpDef.normalize_axis(value, types.first&.rank || 0)
        end,
        axes: lambda do |value, types|
          rank = types.first&.rank || 0
          next (0...rank).to_a if value.nil?

          axes = Array(value).map { |a| OpDef.normalize_axis(a, rank) }
          raise ArgumentError, "repeated axis in #{value.inspect}" unless axes.uniq.size == axes.size

          axes.sort
        end,
        pair: lambda do |value, _types|
          value = [value, value] if value.is_a?(Integer)
          raise ArgumentError, "must be an Integer or two of them, got #{value.inspect}" unless value.is_a?(Array) && value.size == 2 && value.all?(Integer)

          value
        end,
        perm: lambda do |value, types|
          rank = types.first&.rank || 0
          unless value.is_a?(Array) && value.sort == (0...rank).to_a
            raise ArgumentError, "must be a permutation of 0...#{rank}, got #{value.inspect}"
          end

          value
        end
      }.freeze

      # @return [Symbol]
      attr_reader :name
      # @return [Array<Symbol>] the operands' names, in order; for a
      #   variadic op, the one name all its operands share
      attr_reader :operand_names
      # @return [Hash{Symbol => Attribute}] the attributes, in declaration order
      attr_reader :attributes
      # @return [Array<Symbol>] a subset of TRAITS
      attr_reader :traits
      # @return [Symbol] the dtypes the operands may have (DTYPE_CONSTRAINTS)
      attr_reader :dtypes
      # @return [Proc, nil] the gradient rule (see DSL#vjp)
      attr_reader :vjp_rule
      # @return [Symbol, nil] :output if the gradient rule needs the result
      attr_reader :vjp_uses
      # @return [Proc, nil] the decomposition into other ops (see DSL#decompose)
      attr_reader :decompose_rule
      # @return [Registry, nil] the registry the op was defined in, where
      #   its decomposition's op names are looked up
      attr_reader :registry

      # Runs a definition block, and returns the op it defines (not
      # registered: see IR.define_op).
      #
      # @param name [Symbol]
      # @param registry [Registry, nil] the registry it is for
      # @yield the definition, run in a DSL
      # @return [OpDef]
      # @raise [ArgumentError] for an incomplete or inconsistent definition
      def self.define(name, registry: nil, &block)
        raise ArgumentError, "op names must be Symbols, got #{name.inspect}" unless name.is_a?(Symbol)

        dsl = DSL.new
        dsl.instance_eval(&block) if block
        new(name, registry: registry, **dsl.to_h)
      end

      # A non-negative axis.
      #
      # @param axis [Integer] negative axes count from the end
      # @param rank [Integer]
      # @return [Integer]
      # @raise [ArgumentError] unless axis is an Integer in -rank...rank
      def self.normalize_axis(axis, rank)
        raise ArgumentError, "axes must be Integers, got #{axis.inspect}" unless axis.is_a?(Integer)

        n = axis.negative? ? axis + rank : axis
        raise ArgumentError, "axis #{axis} is out of range for rank #{rank}" unless n.between?(0, rank - 1)

        n
      end

      # Builds an op from its parts: use OpDef.define.
      #
      # @private
      def initialize(name, operand_names:, variadic:, attributes:, traits:, dtypes:, infer_rule:, vjp_rule:, vjp_uses:, decompose_rule:, registry: nil)
        raise ArgumentError, "#{name}: needs an infer rule" unless infer_rule
        raise ArgumentError, "#{name}: an extension op needs a decomposition" if traits.include?(:extension) && !decompose_rule

        @name = name
        @operand_names = operand_names.dup.freeze
        @variadic = variadic
        @attributes = attributes.dup.freeze
        @traits = traits.dup.freeze
        @dtypes = dtypes
        @infer_rule = infer_rule
        @vjp_rule = vjp_rule
        @vjp_uses = vjp_uses
        @decompose_rule = decompose_rule
        @registry = registry
        freeze
      end

      # @param trait [Symbol]
      # @return [Boolean]
      def trait?(trait) = traits.include?(trait)

      # @return [Boolean] whether gradients flow through the op
      def differentiable? = !trait?(:non_differentiable)

      # @return [Boolean] whether the op takes any number (>= 1) of operands
      def variadic? = @variadic

      # Checks and normalizes attributes for operands of the given types:
      # unknown names and missing required attributes are errors, defaults
      # fill the rest, and each value goes through its kind.
      #
      # @param operand_types [Array<Type>]
      # @param attrs [Hash{Symbol => Object}]
      # @return [Hash{Symbol => Object}] every attribute, in declaration order
      # @raise [ArgumentError] for an unknown, missing or invalid attribute,
      #   or the wrong number of operands
      def normalize_attrs(operand_types, attrs = {})
        check_operand_count(operand_types)
        unknown = attrs.keys - attributes.keys
        raise ArgumentError, "#{name}: unknown attribute#{"s" if unknown.size > 1} #{unknown.join(", ")}" unless unknown.empty?

        attributes.to_h do |key, attribute|
          value = attrs.fetch(key) { attribute.default }
          raise ArgumentError, "#{name}: missing attribute #{key}" if value.equal?(REQUIRED)

          begin
            [key, ATTRIBUTE_KINDS.fetch(attribute.kind).call(value, operand_types)]
          rescue ArgumentError => e
            raise ArgumentError, "#{name}: attribute #{key}: #{e.message}"
          end
        end
      end

      # The result types for operands of the given types.
      #
      # @param operand_types [Array<Type>]
      # @param attrs [Hash{Symbol => Object}] normalized (see #normalize_attrs)
      # @return [Array<Type>]
      # @raise [ArgumentError] for operands of the wrong number, dtype or shape
      def infer(operand_types, attrs)
        check_operand_count(operand_types)
        if dtypes == :float && (bad = operand_types.find { |t| !t.float? })
          raise ArgumentError, "#{name}: expects floating-point operands, got #{bad}"
        end

        begin
          result = @infer_rule.call(*operand_types, **attrs)
        rescue ArgumentError => e
          raise ArgumentError, "#{name}: #{e.message}"
        end
        results = Array(result)
        unless !results.empty? && results.all?(Type)
          raise TypeError, "#{name}: the infer rule must return a Type or an Array of Types, got #{result.inspect}"
        end

        results
      end

      # @return [String]
      def inspect = "#<#{self.class} #{name}>"

      # @param operand_types [Array<Type>]
      # @return [void]
      # @raise [ArgumentError] for the wrong number of operands
      # @private
      def check_operand_count(operand_types)
        if variadic?
          raise ArgumentError, "#{name}: expects at least one operand" if operand_types.empty?
        elsif operand_types.size != operand_names.size
          raise ArgumentError, "#{name}: expects #{operand_names.size} operand#{"s" unless operand_names.size == 1} " \
            "(#{operand_names.join(", ")}), got #{operand_types.size}"
        end
      end

      # The language of IR.define_op's block.
      class DSL
        # Starts an empty definition.
        #
        # @private
        def initialize
          @operand_names = []
          @variadic = false
          @attributes = {}
          @traits = []
          @dtypes = :any
          @infer_rule = nil
          @vjp_rule = nil
          @vjp_uses = nil
          @decompose_rule = nil
        end

        # Names the operands, in order.
        #
        # @param names [Array<Symbol>]
        # @return [void]
        def operands(*names)
          raise ArgumentError, "operand names must be Symbols, got #{names.inspect}" unless names.all?(Symbol)

          @operand_names = names
          @variadic = false
        end

        # Makes the op variadic: it takes one or more operands, all called
        # `name`. The infer rule gets them as separate arguments; kernels
        # get them as one Array.
        #
        # @param name [Symbol]
        # @return [void]
        def variadic(name)
          raise ArgumentError, "operand names must be Symbols, got #{name.inspect}" unless name.is_a?(Symbol)

          @operand_names = [name]
          @variadic = true
        end

        # Declares an attribute.
        #
        # @param name [Symbol]
        # @param kind [Symbol] a key of ATTRIBUTE_KINDS
        # @param default [Object] the value when none is given; without one,
        #   the attribute is required
        # @return [void]
        def attribute(name, kind, default: REQUIRED)
          raise ArgumentError, "unknown attribute kind #{kind.inspect}" unless ATTRIBUTE_KINDS.key?(kind)
          raise ArgumentError, "attribute #{name} is declared twice" if @attributes.key?(name)

          @attributes[name] = Attribute.new(kind: kind, default: default)
        end

        # Gives the op traits.
        #
        # @param names [Array<Symbol>] members of TRAITS
        # @return [void]
        def traits(*names)
          unknown = names - TRAITS
          raise ArgumentError, "unknown traits: #{unknown.join(", ")}" unless unknown.empty?

          @traits |= names
        end

        # Restricts the operands' dtypes.
        #
        # @param constraint [Symbol] a member of DTYPE_CONSTRAINTS
        # @return [void]
        def dtypes(constraint)
          raise ArgumentError, "unknown dtype constraint #{constraint.inspect}" unless DTYPE_CONSTRAINTS.include?(constraint)

          @dtypes = constraint
        end

        # The type inference rule: takes the operands' Types positionally
        # and the normalized attributes as keywords; returns the result's
        # Type (or an Array of Types, one per result). Raises ArgumentError
        # for operands it does not accept.
        #
        # @return [void]
        def infer(&rule)
          @infer_rule = rule
        end

        # The gradient rule (vector-Jacobian product): takes an op emitter,
        # the results' gradient (an Array of them for a multi-result op),
        # the operands (and the results, with uses: :output), positionally,
        # and the attributes as keywords; returns one gradient per operand,
        # each nil (none), a value of the operand's type, or a Proc giving
        # that value, which is called only if the operand needs a gradient
        # (for gradients that cost as much as the op itself: matmul's,
        # conv2d's).
        #
        # @param uses [Symbol, nil] :output if the rule needs the op's result
        # @return [void]
        def vjp(uses: nil, &rule)
          @vjp_rule = rule
          @vjp_uses = uses
        end

        # The decomposition into other ops (required for extension ops):
        # takes an op emitter (a Builder, say) and the operands, positionally,
        # with the attributes as keywords; emits other ops through the
        # emitter, and returns the result (or an Array of results).
        #
        # @return [void]
        def decompose(&rule)
          @decompose_rule = rule
        end

        # @return [Hash{Symbol => Object}] the definition, as OpDef.new takes it
        # @private
        def to_h
          {
            operand_names: @operand_names, variadic: @variadic, attributes: @attributes, traits: @traits, dtypes: @dtypes,
            infer_rule: @infer_rule, vjp_rule: @vjp_rule, vjp_uses: @vjp_uses, decompose_rule: @decompose_rule
          }
        end
      end
    end
  end
end
