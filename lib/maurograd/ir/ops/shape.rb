module Maurograd
  module IR
    # Shape ops: they move or copy elements, without arithmetic.

    # The elements in a new shape, in row-major order (no -1: the caller
    # resolves it).
    define_op :reshape do
      operands :x
      attribute :shape, :shape
      infer do |x, shape:|
        size = shape.reduce(1, :*)
        raise ArgumentError, "cannot reshape #{x} (#{x.size} elements) to #{shape.inspect} (#{size})" unless size == x.size

        x.with_shape(shape)
      end
      vjp { |b, g, x, **| [b.reshape(g, shape: x.shape)] }
    end

    # Permutes the axes: result axis i is operand axis perm[i].
    define_op :transpose do
      operands :x
      attribute :perm, :perm
      infer { |x, perm:| x.with_shape(perm.map { |axis| x.shape[axis] }) }
      vjp { |b, g, _x, perm:| [b.transpose(g, perm: perm.each_index.sort_by { |i| perm[i] })] }
    end

    # Stretches size-1 axes, and adds leading ones, under NumPy's
    # broadcasting rules.
    define_op :broadcast_to do
      operands :x
      attribute :shape, :shape
      infer do |x, shape:|
        raise ArgumentError, "cannot broadcast #{x} to #{shape.inspect}" unless IR.broadcast_shapes(x.shape, shape) == shape

        x.with_shape(shape)
      end
      vjp { |b, g, x, **| [IR.sum_to(b, g, x.shape)] }
    end

    # Elements start...stop (stop excluded) along axis, everything along
    # the others: 0 <= start <= stop <= the axis' size.
    define_op :slice do
      operands :x
      attribute :axis, :axis
      attribute :start, :integer
      attribute :stop, :integer
      infer do |x, axis:, start:, stop:|
        size = x.shape[axis]
        unless start.between?(0, stop) && stop <= size
          raise ArgumentError, "cannot slice #{start}...#{stop} from axis #{axis} of #{x} (needs 0 <= start <= stop <= #{size})"
        end

        x.with_shape(x.shape.dup.tap { |s| s[axis] = stop - start })
      end
      vjp { |b, g, x, axis:, start:, stop:| [b.pad(g, axis: axis, before: start, after: x.shape[axis] - stop)] }
    end

    # Zeros added before and after axis: the inverse of slice.
    define_op :pad do
      operands :x
      attribute :axis, :axis
      attribute :before, :integer
      attribute :after, :integer
      infer do |x, axis:, before:, after:|
        raise ArgumentError, "padding must be >= 0, got #{before} and #{after}" if before.negative? || after.negative?

        x.with_shape(x.shape.dup.tap { |s| s[axis] += before + after })
      end
      vjp { |b, g, x, axis:, before:, **| [b.slice(g, axis: axis, start: before, stop: before + x.shape[axis])] }
    end

    # Joins operands along axis; their other axes must agree.
    define_op :concat do
      variadic :xs
      attribute :axis, :axis
      infer do |*xs, axis:|
        dtype = Type.common_dtype(*xs)
        first = xs.first
        xs.each do |x|
          next if x.rank == first.rank && x.shape.each_index.all? { |i| i == axis || x.shape[i] == first.shape[i] }

          raise ArgumentError, "cannot concatenate #{xs.join(", ")} along axis #{axis}"
        end
        Type.new(shape: first.shape.dup.tap { |s| s[axis] = xs.sum { |x| x.shape[axis] } }, dtype: dtype)
      end
      vjp do |b, g, *xs, axis:|
        start = 0
        xs.map do |x|
          stop = start + x.shape[axis]
          b.slice(g, axis: axis, start: start, stop: stop).tap { start = stop }
        end
      end
    end
  end
end
