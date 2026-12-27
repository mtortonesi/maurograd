module Maurograd
  module CUDA
    # The backend's kernels, one per op and dtypes, generated and compiled
    # on first use: each op as a Codegen::Kernel of its own (Emitter,
    # Compiler).
    module Ops
      NONE = [].freeze
      private_constant :NONE

      @functions = {}
      @reductions = {}

      class << self
        # An op of one array.
        #
        # @param op [Symbol] one of Codegen::Kernel::UNARY, but pow and cast
        # @param x [CUDA::Array]
        # @return [CUDA::Array]
        def unary(op, x)
          dtype = x.dtype
          f = @functions[[op, dtype]] ||= function(op, [dtype]) { |k, a| k.apply(op, a) }
          f.map([x], NONE)[0]
        end

        # An op of two arrays of one dtype, broadcasting.
        #
        # @param op [Symbol] one of Codegen::Kernel::BINARY
        # @param a [CUDA::Array]
        # @param b [CUDA::Array]
        # @return [CUDA::Array]
        # @raise [ArgumentError] for different dtypes, or shapes that don't
        #   broadcast
        def binary(op, a, b)
          dtype = a.dtype
          f = @functions[[op, dtype]] ||= function(op, [dtype, dtype]) { |k, x, y| k.apply(op, x, y) }
          f.map([a, b], NONE)[0]
        end

        # An op of an array and a number, which takes the array's dtype.
        #
        # @param op [Symbol] one of Codegen::Kernel::BINARY
        # @param x [CUDA::Array]
        # @param number [Numeric]
        # @param first [Boolean] whether the number is the first operand
        # @return [CUDA::Array]
        # @raise [ArgumentError] for a number an i32 can't hold
        def scalar(op, x, number, first: false)
          dtype = x.dtype
          raise ArgumentError, "#{number} is not an i32 value" if dtype == :i32 && !(number == number.floor && number.between?(-2**31, 2**31 - 1))

          f = @functions[[op, dtype, first]] ||= function(op, [dtype]) do |k, a|
            n = k.literal(0, dtype)
            first ? k.apply(op, n, a) : k.apply(op, a, n)
          end
          f.map([x], [number])[0]
        end

        # @param x [CUDA::Array]
        # @param exponent [Numeric]
        # @return [CUDA::Array] x ** exponent (x * x for 2)
        def pow(x, exponent)
          dtype = x.dtype
          square = exponent == 2
          f = @functions[[:pow, dtype, square]] ||= function(:pow, [dtype]) { |k, a| k.apply(:pow, a, exponent: square ? 2 : 0.5) }
          f.map([x], square ? NONE : [exponent])[0]
        end

        # @param x [CUDA::Array]
        # @param dtype [Symbol]
        # @return [CUDA::Array] x itself if it has that dtype
        def cast(x, dtype)
          return x if x.dtype == dtype

          casting(x.dtype, dtype).map([x], NONE)[0]
        end

        # @param x [CUDA::Array]
        # @return [CUDA::Array] x if it is contiguous, else a copy that is
        def contiguous(x) = x.contiguous? ? x : casting(x.dtype, x.dtype).map([x], NONE)[0]

        # Copies x into a part of an array being built.
        #
        # @param part [CUDA::Array] a view, of x's shape and dtype
        # @param x [CUDA::Array]
        # @return [CUDA::Array] part
        def copy_into(part, x) = casting(x.dtype, x.dtype).map_into(part, [x], NONE)

        # @param indices [CUDA::Array] i32, checked to be in range
        # @param num_classes [Integer]
        # @param dtype [Symbol]
        # @return [CUDA::Array] indices' shape + [num_classes], 1 at each index
        def one_hot(indices, num_classes, dtype)
          classes = CUDA.from_binary((0...num_classes).to_a.pack("l*"), :i32, [num_classes])
          f = @functions[[:one_hot, dtype]] ||= function(:one_hot, %i[i32 i32]) do |k, i, c|
            k.apply(:cast, k.apply(:mul, k.apply(:greater_equal, i, c), k.apply(:greater_equal, c, i)), dtype: dtype)
          end
          f.map([CUDA.reshape(contiguous(indices), [*indices.shape, 1]), classes], NONE)[0]
        end

        # op(a) op(b), op transposing or not, through cuBLAS: transposed
        # views are read in place; other views it can't read are copied.
        #
        # @param a [CUDA::Array] a matrix, f32 or f64
        # @param b [CUDA::Array] of a's dtype
        # @param transpose_a [Boolean]
        # @param transpose_b [Boolean]
        # @return [CUDA::Array]
        # @raise [ArgumentError] for operands that don't go together
        def matmul(a, b, transpose_a, transpose_b)
          a = contiguous(a) unless CUDA.blas_layout?(a)
          b = contiguous(b) unless CUDA.blas_layout?(b)
          CUDA.matmul(a, b, transpose_a, transpose_b)
        end

        # @param op [Symbol] :reduce_sum or :reduce_max
        # @param x [CUDA::Array]
        # @param axes [Array<Integer>]
        # @param keepdims [Boolean]
        # @return [CUDA::Array] in x's dtype; x itself for no axes
        def reduce(op, x, axes, keepdims)
          dtype = x.dtype
          partial, empty, functions = @reductions[[op, dtype]] ||= reduction(op, dtype)
          CUDA.reduce(functions, partial, empty, x, axes, keepdims)
        end

        private

        def casting(from, to)
          @functions[[:cast, from, to]] ||= function(:cast, [from]) { |k, a| k.apply(:cast, a, dtype: to) }
        end

        # The compiled kernel whose result the block computes from inputs
        # of the dtypes. Its shape stands for any (see Emitter).
        def function(op, dtypes)
          kernel = Codegen::Kernel.new(op, [1])
          kernel.output(yield(kernel, *dtypes.map { |dtype| kernel.input(dtype, [1]) }))
          program = Emitter.emit(kernel)
          Compiler.default.compile(program.source).function(program.name, program.inputs, program.outputs, program.params.size)
        end

        # [the dtype of partial results, the result for no elements, the
        # kernels].
        def reduction(op, dtype)
          library = Compiler.default.compile(Emitter.reduction(op, dtype))
          functions = %w[first_partial first_result next_partial next_result].map { |name| library.function("mg_#{name}", [dtype], [dtype], 0) }
          return [:f64, 0, functions] if op == :reduce_sum

          [dtype, (dtype == :i32) ? -2**31 : -Float::INFINITY, functions]
        end
      end
    end
  end
end
