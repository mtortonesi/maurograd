module Maurograd
  module Codegen
    # Splits an IR function into fusion groups, chains of elementwise ops
    # and the reductions of their results, each computed by one generated
    # kernel (Kernel), and schedules them
    # among the function's other operations. Codegen::FusedExecutor runs
    # the result.
    #
    # A group:
    # - its members: elementwise ops (Kernel::UNARY and Kernel::BINARY:
    #   the IR's elementwise ops and cast) whose results all have one
    #   shape, the kernel's iteration shape, each reading another member's
    #   result or values from outside the group; and reductions (reduce_sum,
    #   reduce_max) of those results, which end the group: no member reads
    #   them;
    # - its inputs: the values from outside the group it reads. Views of
    #   values (broadcast_to, transpose, reshape, slice) and 0-d constants
    #   feeding members are taken into the kernel (absorbed): it reads the
    #   viewed value through the view's strides, and constants as literals.
    #   A reshape of a view the backend would copy (not contiguous) is not
    #   absorbed: the copy is the input;
    # - its outputs: the members' results read outside the group, or
    #   returned.
    #
    # Groups are grown greedily, in the function's order, an op joining
    # the group (or merging the groups) of the operands it reads when the
    # result has one shape and no path leaves the group and comes back to
    # it (through an op outside, or a reduction: a reduction of a member,
    # read by a later op, as in a softmax, splits them), so that groups and
    # the other operations still form an acyclic graph. A reduction joins
    # the group of the value it reduces. Groups of a single op stay
    # that op, as do groups the kernel can't take (more than 250 buffers,
    # or no outputs).
    #
    # The schedule (#steps): the operations outside groups and the groups
    # (at the place of their last member, or later where an operation
    # between their members reads them), in the function's order otherwise,
    # random draws kept in it; views and constants only groups read are
    # dropped. The inputs of a group are assumed laid out as the backend's
    # kernels leave them (contiguous, views apart); Runner#accepts? checks
    # it when the group runs.
    class Partitioner
      # Ops a group computes.
      FUSIBLE = (Kernel::UNARY + Kernel::BINARY).to_h { |op| [op, true] }.freeze

      # Reductions a group ends with.
      REDUCTIONS = Kernel::REDUCTIONS.to_h { |op| [op, true] }.freeze

      # Ops a group absorbs.
      ABSORBED = (Kernel::VIEWS + [:constant]).to_h { |op| [op, true] }.freeze

      # Most buffers (inputs and outputs) a kernel of a group may have.
      MAX_BUFFERS = 250

      # A fusion group, as scheduled.
      #
      # - id: its index among the groups (the kernel is "k<id>");
      # - members: its elementwise operations, in the function's order;
      # - absorbed: the views and constants its kernel absorbs, in order;
      # - inputs: the values it reads (IR::Value), in the kernel's order;
      # - outputs: the values it writes, in the kernel's order;
      # - operations: absorbed and members, in the function's order, as they
      #   run unfused;
      # - kernel: its Kernel, named "k<id>".
      Group = Struct.new(:id, :members, :absorbed, :inputs, :outputs, :operations, :kernel) do
        # @return [Array<IR::Value>] the values the group reads
        def operands = inputs

        # @return [Array<IR::Value>] the values the group defines
        def results = outputs

        # @return [String]
        def to_s = "fused kernel k#{id} [#{kernel.shape.join("x")}] (#{members.map(&:name).join(", ")})"

        # @return [String]
        def inspect = "#<group #{self}>"
      end

      # @return [IR::Function]
      attr_reader :function

      # @return [Array<Group>] the groups, by id
      attr_reader :groups

      # @return [Array<IR::Operation, Group>] what runs, in order
      attr_reader :steps

      # @param function [IR::Function] the function, every op of which runs
      #   as the backend's kernel (decompositions applied)
      def initialize(function)
        @function = function
        @body = function.body
        @producer = {}
        @body.each_with_index { |o, i| o.results.each { |r| @producer[r.id] = i } }
        @consumers = Hash.new { |h, k| h[k] = [] }
        @body.each_with_index { |o, i| o.operands.each { |v| @consumers[v.id] << i } }
        @returned = function.returns.to_h { |v| [v.id, true] }
        clusters = partition
        @groups = []
        clusters.each { |c| (g = group(c, @groups.size)) && @groups << g }
        @steps = schedule(@groups)
      end

      # @return [String]
      def inspect = "#<#{self.class.name} @#{function.name}: #{@groups.size} groups of #{@groups.sum { |g| g.members.size }} ops, #{@steps.size} steps>"

      private

      # A group while it grows: bits (the groups merged into it, as bits of
      # an Integer), members (indices), external (value id => value read
      # from outside), parent (the group it merged into), above (bits of
      # the groups its operands depended on when it took them in) and below
      # (bits of its own and of all the groups that depend on it).
      Cluster = Struct.new(:bits, :shape, :members, :external, :parent, :above, :below)
      private_constant :Cluster

      # The clusters, grown greedily. deps[value id]: the clusters (bits)
      # the value depended on, through any path, when its op was placed.
      # Those clusters may since have grown to read others, on which the
      # value then depends too (a cluster runs as a whole). deps isn't
      # updated: each cluster's below is, and a value depends on a cluster
      # if any of its deps is in the cluster's below.
      def partition
        @cluster_of = {}
        @reduction = {}
        clusters = []
        deps = Hash.new(0)
        @body.each_with_index do |op, i|
          mask = op.operands.inject(0) { |m, v| m | deps[v.id] }
          if fusible?(op)
            cluster = place(op, i, clusters, deps)
            mask |= cluster.bits
          elsif (cluster = reduction?(op) && cluster_of(op.operands.first))
            cluster.members << i
            @cluster_of[i] = cluster
            @reduction[i] = true
            mask |= cluster.bits
          end
          op.results.each { |r| deps[r.id] = mask }
        end
        clusters.select { |c| c.parent.nil? }
      end

      def fusible?(op)
        FUSIBLE.key?(op.name) && op.results.size == 1 && op.operands.all? { |v| Kernel::DTYPES.include?(v.dtype) } &&
          Kernel::DTYPES.include?(op.results.first.dtype)
      end

      def reduction?(op)
        REDUCTIONS.key?(op.name) && Kernel::DTYPES.include?(op.operands.first.dtype) && !op.attrs[:axes].empty?
      end

      # Adds the op to the cluster of the operands it reads (merging them),
      # or a new one.
      def place(op, index, clusters, deps)
        shape = op.results.first.shape
        candidates = op.operands.filter_map { |v| cluster_of(v) }.uniq.select { |c| c.shape == shape }
        sets = []
        sets << candidates unless candidates.empty?
        sets.concat(candidates.zip) if candidates.size > 1
        set = sets.find { |s| convex?(op, s, deps) }
        target = set ? merge(set) : new_cluster(clusters, shape)
        target.members << index
        @cluster_of[index] = target
        depend(target, op.operands.inject(0) { |m, v| m | deps[v.id] }, clusters)
        op.operands.each { |v| target.external[v.id] = v unless cluster_of(v).equal?(target) }
        target
      end

      def new_cluster(clusters, shape)
        cluster = Cluster.new(1 << clusters.size, shape, [], {}, nil, 0, 1 << clusters.size)
        clusters << cluster
        cluster
      end

      # Records that the cluster depends on the clusters in mask (bits):
      # it, and what depends on it, go below them and all they depend on.
      def depend(cluster, mask, clusters)
        return if mask & ~cluster.above == 0

        cluster.above |= mask
        clusters.each { |c| c.below |= cluster.below if c.parent.nil? && c.below & mask != 0 }
      end

      # Whether the op and the clusters together keep every path between
      # them inside: no value they read from outside depends on them.
      def convex?(op, set, deps)
        below = set.inject(0) { |m, c| m | c.below }
        op.operands.each do |v|
          next if set.include?(cluster_of(v))
          return false if deps[v.id] & below != 0
        end
        return true if set.size == 1

        set.all? do |c|
          others = set.inject(0) { |m, o| o.equal?(c) ? m : m | o.below }
          c.external.each_value.none? { |v| !set.include?(cluster_of(v)) && deps[v.id] & others != 0 }
        end
      end

      def merge(set)
        target, *rest = set
        rest.each do |c|
          c.parent = target
          target.bits |= c.bits
          target.below |= c.below
          target.members.concat(c.members)
          c.external.each { |id, v| target.external[id] = v }
        end
        target.above = 0 unless rest.empty? # below grew: depend is to pass it on
        target.members.sort!
        target.external.delete_if { |_, v| cluster_of(v).equal?(target) } unless rest.empty?
        target
      end

      # The cluster whose member defines the value, or nil (and for
      # reductions: their results are read outside the cluster only).
      def cluster_of(value)
        index = @producer[value.id] or return nil
        return nil if @reduction[index]
        cluster = @cluster_of[index] or return nil
        cluster = cluster.parent while cluster.parent
        cluster
      end

      # The Group of a cluster, with its kernel, or nil to leave its ops
      # unfused.
      def group(cluster, id)
        return nil if cluster.members.size < 2

        members = cluster.members.map { |i| @body[i] }
        member = cluster.members.to_h { |i| [i, true] }
        kernel = Kernel.new("k#{id}", cluster.shape)
        @map = {}
        @inputs = []
        @absorbed = {}
        members.each do |op|
          operands = op.operands.map { |v| kernel_value(kernel, v) }
          @map[op.results.first.id] = kernel.apply(op.name, *operands, **op.attrs)
        end
        outputs = members.map { |op| op.results.first }.select do |r|
          @returned[r.id] || @consumers[r.id].any? { |i| !member[i] }
        end
        return nil if outputs.empty? || @inputs.size + outputs.size > MAX_BUFFERS

        outputs.each { |r| kernel.output(@map[r.id]) }
        absorbed = @absorbed.keys.sort
        operations = (absorbed + cluster.members).sort.map { |i| @body[i] }
        Group.new(id, members, absorbed.map { |i| @body[i] }, @inputs, outputs, operations, kernel)
      rescue ArgumentError
        nil
      end

      # The kernel's value for an IR value a member reads: a member's
      # result, a literal, a view of an input, or an input.
      def kernel_value(kernel, value)
        @map.fetch(value.id) do
          index = @producer[value.id]
          op = index && @body[index]
          @map[value.id] = if op && ABSORBED.key?(op.name) && absorbable?(op)
            @absorbed[index] = true
            if op.name == :constant
              kernel.literal(op.attrs[:value], op.attrs[:dtype])
            else
              kernel.apply(op.name, kernel_value(kernel, op.operands.first), **op.attrs)
            end
          else
            @inputs << value
            kernel.input(value.dtype, value.shape)
          end
        end
      end

      # Whether the kernel can take a view (or constant) in: its operand
      # chain down to an input or constant views it as the backend would,
      # reshapes only of contiguous views, only broadcasts of constants.
      def absorbable?(op)
        layout(op.results.first) != :input
      end

      # The layout the backend gives a value made by absorbable ops:
      # [shape, strides] of the input it views (assumed contiguous), or
      # :literal for a broadcast constant, or :input where it isn't one.
      def layout(value)
        @layouts ||= {}
        @layouts.fetch(value.id) do
          index = @producer[value.id]
          op = index && @body[index]
          @layouts[value.id] = if op.nil? || !ABSORBED.key?(op.name)
            :input
          elsif op.name == :constant
            :literal
          else
            base = layout(op.operands.first)
            view_layout(op, base, op.operands.first)
          end
        end
      end

      def view_layout(op, base, operand)
        return (op.name == :broadcast_to) ? :literal : :input if base == :literal

        strides = (base == :input) ? Kernel.contiguous_strides(operand.shape) : base
        shape = operand.shape
        case op.name
        when :broadcast_to
          target = op.attrs[:shape]
          lead = target.size - shape.size
          Array.new(target.size) { |i| (i < lead || shape[i - lead] == 1) ? 0 : strides[i - lead] }
        when :transpose
          op.attrs[:perm].map { |i| strides[i] }
        when :reshape
          contiguous?(shape, strides) ? Kernel.contiguous_strides(op.attrs[:shape]) : :input
        when :slice
          strides
        end
      end

      def contiguous?(shape, strides)
        stride = 1
        shape.zip(strides).reverse_each do |d, s|
          return false if d != 1 && s != stride
          stride *= d
        end
        true
      end

      # The steps: kept operations and groups, in an order every value is
      # defined before it is read (Kahn's, by position in the function:
      # an operation's index, a group's last member's). Random draws read
      # no values, so each runs at its position: in the function's order.
      def schedule(groups)
        in_group = {}
        groups.each { |g| g.members.each { |o| in_group[@producer[o.results.first.id]] = g } }
        kept = kept_operations(groups, in_group)

        items = kept.map { |i| [i, @body[i]] } + groups.map { |g| [@producer[g.members.last.results.first.id], g] }
        items.sort_by!(&:first)
        position = {}
        items.each_with_index { |(_, item), n| position[item] = n }
        definer = {}
        items.each { |_, item| item.results.each { |r| definer[r.id] = item } }

        waiting = Array.new(items.size, 0)
        dependents = Array.new(items.size) { [] }
        items.each_with_index do |(_, item), n|
          sources = item.operands.filter_map { |v| definer[v.id] }.uniq.map { |d| position[d] }
          sources.each do |s|
            waiting[n] += 1
            dependents[s] << n
          end
        end

        ready = MinHeap.new
        waiting.each_with_index { |w, n| ready.push(n) if w.zero? }
        order = []
        until ready.empty?
          n = ready.pop
          order << items[n].last
          dependents[n].each { |d| ready.push(d) if (waiting[d] -= 1).zero? }
        end
        raise IR::Error, "fusion groups of @#{function.name} form a cycle" unless order.size == items.size

        order
      end

      # Indices of the operations that run outside groups: all but members
      # and the absorbed views and constants nothing else reads.
      def kept_operations(groups, in_group)
        read = {}
        groups.each { |g| g.inputs.each { |v| read[v.id] = true } }
        kept = []
        (@body.size - 1).downto(0) do |i|
          next if in_group[i]

          op = @body[i]
          next if ABSORBED.key?(op.name) && op.results.none? { |r| read[r.id] || @returned[r.id] }

          op.operands.each { |v| read[v.id] = true }
          kept << i
        end
        kept.reverse
      end

      # A binary min-heap of Integers.
      class MinHeap
        # An empty heap.
        def initialize = @a = []

        # @return [Boolean]
        def empty? = @a.empty?

        # @param x [Integer]
        # @return [void]
        def push(x)
          a = @a
          a << x
          i = a.size - 1
          while i > 0 && a[(p = (i - 1) / 2)] > a[i]
            a[p], a[i] = a[i], a[p]
            i = p
          end
        end

        # Takes the least element out.
        #
        # @return [Integer]
        def pop
          a = @a
          top = a.first
          last = a.pop
          return top if a.empty?

          a[0] = last
          i = 0
          loop do
            l = 2 * i + 1
            r = l + 1
            m = i
            m = l if l < a.size && a[l] < a[m]
            m = r if r < a.size && a[r] < a[m]
            break if m == i

            a[m], a[i] = a[i], a[m]
            i = m
          end
          top
        end
      end
      private_constant :MinHeap
    end
  end
end
