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
      @poolings = {}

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
        def contiguous(x) = x.contiguous? ? x : copy(x)

        # @param x [CUDA::Array]
        # @return [CUDA::Array] a contiguous copy, in memory of its own
        def copy(x) = casting(x.dtype, x.dtype).map([x], NONE)[0]

        # Copies x into a part of an array being built.
        #
        # @param part [CUDA::Array] a view, of x's shape and dtype
        # @param x [CUDA::Array]
        # @return [CUDA::Array] part
        def copy_into(part, x) = casting(x.dtype, x.dtype).map_into(part, [x], NONE)

        # @param indices [CUDA::Array] i32; one out of range gives zeros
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

        # x with a x = b, through cuSOLVER's LU factorization. Waits for the
        # GPU, to know whether a is singular (as #inv and #logdet do).
        #
        # @param a [CUDA::Array] [n, n], f32 or f64
        # @param b [CUDA::Array] [n] or [n, k], of a's dtype
        # @return [CUDA::Array] of b's shape; NaN if a has NaNs or infinities
        # @raise [ArgumentError] for a singular a, or operands that don't go
        #   together
        def solve(a, b)
          square!(:solve, a)
          raise ArgumentError, "solve: dtypes differ" unless b.dtype == a.dtype

          n = a.shape[0]
          raise ArgumentError, "solve: b must be [n] or [n, k] with n = #{n}" unless [1, 2].include?(b.ndim) && b.shape[0] == n
          return CUDA.full(b.shape, 0, b.dtype) if b.size.zero?

          # cuSOLVER is column-major: it reads, and writes, transposes.
          factored(:solve, a, b.shape) do |lu, pivots|
            next CUDA.lu_solve(lu, pivots, copy(b), false) if b.ndim == 1

            x = CUDA.lu_solve(lu, pivots, transposed(b), false)
            transposed(x).tap { CUDA.release(x) }
          end
        end

        # The inverse of a, through cuSOLVER (see #solve).
        #
        # @param a [CUDA::Array] [n, n], f32 or f64
        # @return [CUDA::Array] [n, n]; NaN if a has NaNs or infinities
        # @raise [ArgumentError] for a singular a, or one that isn't square
        def inv(a)
          square!(:inv, a)
          return CUDA.full(a.shape, 0, a.dtype) if a.size.zero?

          # a' z = 1 is what cuSOLVER solves for its columns, z's rows, so
          # they are the inverse's.
          factored(:inv, a, a.shape) { |lu, pivots| CUDA.lu_solve(lu, pivots, identity(a.shape[0], a.dtype), true) }
        end

        # log |det a|, through cuSOLVER (see #solve).
        #
        # @param a [CUDA::Array] [n, n], f32 or f64
        # @return [CUDA::Array] a scalar: -Infinity if a is singular, NaN if
        #   it has NaNs or infinities
        # @raise [ArgumentError] for an a that isn't square
        def logdet(a)
          square!(:logdet, a)
          return CUDA.full([], 0, a.dtype) if a.size.zero?

          factored(:logdet, a, [], singular: -Float::INFINITY) do |lu, _pivots|
            # (In f64, as the CPU's.)
            steps = [CUDA.diagonal(lu)]
            steps << casting(a.dtype, :f64).map([steps.last], NONE)[0]
            steps << unary(:abs, steps.last)
            steps << unary(:log, steps.last)
            total = reduce(:reduce_sum, steps.last, [0], false)
            casting(:f64, a.dtype).map([total], NONE)[0].tap { CUDA.release(total, *steps) }
          end
        end

        # @param op [Symbol] :reduce_sum or :reduce_max
        # @param x [CUDA::Array]
        # @param axes [Array<Integer>]
        # @param keepdims [Boolean]
        # @return [CUDA::Array] in x's dtype; x itself for no axes
        def reduce(op, x, axes, keepdims)
          dtype = x.dtype
          empty, functions = @reductions[[op, dtype]] ||= reduction(op, dtype)
          CUDA.reduce(functions, partial_dtype(op, dtype), empty, x, axes, keepdims)
        end

        # The dtype of a reduction's partial results: for sums, f64 (i32's
        # keep 64-bit integers in it).
        #
        # @param op [Symbol] :reduce_sum or :reduce_max
        # @param dtype [Symbol] what it reduces
        # @return [Symbol]
        def partial_dtype(op, dtype) = (op == :reduce_sum) ? :f64 : dtype

        # The kernels that reduce partial results.
        #
        # @param op [Symbol] :reduce_sum or :reduce_max
        # @param dtype [Symbol] of the result
        # @return [Array(Function, Function)] to partial results again, and
        #   to the result
        def partial_reductions(op, dtype) = (@reductions[[op, dtype]] ||= reduction(op, dtype)).last.last(2)

        # Max pooling of x [N, C, H, W].
        #
        # @param x [CUDA::Array] f32 or f64
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [Array(CUDA::Array, CUDA::Array)] the maxima [N, C, OH, OW]
        #   and, i32, their indices in x (-1 for a padding cell)
        # @raise [ArgumentError] for a window that doesn't fit x
        def maxpool2d(x, kernel, stride, padding)
          window = window(x, kernel, stride, padding)
          shape = [*x.shape[0, 2], *window.last(2)]
          pooling(x.dtype).first.run([contiguous(x)], [shape, shape], [shape.reduce(:*), *window])
        end

        # The gradient of max pooling with respect to its input.
        #
        # @param g [CUDA::Array] the output gradient [N, C, OH, OW]
        # @param argmax [CUDA::Array] what maxpool2d gave with the maxima
        # @param x [CUDA::Array] the input (only its shape is used)
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [CUDA::Array] of x's shape
        # @raise [ArgumentError] for a g or argmax of another shape
        def maxpool2d_grad(g, argmax, x, kernel, stride, padding)
          window = window(x, kernel, stride, padding)
          shape = [*x.shape[0, 2], *window.last(2)]
          raise ArgumentError, "maxpool2d_grad: dtypes differ" unless g.dtype == x.dtype
          raise ArgumentError, "maxpool2d_grad: g and argmax must have shape #{shape.inspect}" unless g.shape == shape && argmax.shape == shape

          pooling(x.dtype).last.run([contiguous(g), contiguous(argmax)], [x.shape], [x.size, *window]).first
        end

        # Convolution of x [N, C, H, W] with w [Cout, C, KH, KW].
        #
        # @param x [CUDA::Array] f32 or f64
        # @param w [CUDA::Array] of x's dtype
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [CUDA::Array] [N, Cout, OH, OW]
        # @raise [NotImplementedError] in an extension built without cuDNN
        #   (as for the next two)
        def conv2d(x, w, stride, padding)
          cudnn!(:conv2d)
          CUDA.conv2d(contiguous(x), contiguous(w), stride, padding)
        end

        # The gradient of conv2d with respect to its weight.
        #
        # @param x [CUDA::Array] [N, C, H, W]
        # @param g [CUDA::Array] the output gradient [N, Cout, OH, OW]
        # @param kernel [Array<Integer>] [KH, KW]
        # @param stride [Integer]
        # @param padding [Integer]
        # @return [CUDA::Array] [Cout, C, KH, KW]
        def conv2d_weight_grad(x, g, kernel, stride, padding)
          cudnn!(:conv2d_weight_grad)
          CUDA.conv2d_weight_grad(contiguous(x), contiguous(g), kernel, stride, padding)
        end

        # Transposed convolution of x [N, Cin, H, W] with w [Cin, Cout, KH, KW].
        #
        # @param x [CUDA::Array]
        # @param w [CUDA::Array]
        # @param stride [Integer]
        # @param padding [Integer]
        # @param output_padding [Array<Integer>] [along H, along W]
        # @return [CUDA::Array] [N, Cout, OH, OW]
        def conv_transpose2d(x, w, stride, padding, output_padding)
          cudnn!(:conv_transpose2d)
          CUDA.conv_transpose2d(contiguous(x), contiguous(w), stride, padding, output_padding)
        end

        private

        def square!(name, a)
          raise ArgumentError, "#{name} needs f32 or f64, got i32" if a.dtype == :i32
          raise ArgumentError, "#{name} needs a square matrix, got shape #{a.shape.inspect}" unless a.ndim == 2 && a.shape[0] == a.shape[1]
        end

        # A contiguous copy of a matrix's transpose. (Views are released
        # too: they would hold their memory until a garbage collection.)
        def transposed(x)
          view = CUDA.transpose(x, [1, 0])
          copy(view).tap { CUDA.release(view) }
        end

        # What the block computes from a's LU factors and their pivots, as
        # CUDA.lu gives them for a's transpose, unless a is singular, which raises
        # ArgumentError or gives the number of that name, or has values
        # that aren't finite, which gives NaN: cuSOLVER would take a NaN for
        # a zero, and a finite result would come out.
        def factored(name, a, shape, singular: nil)
          magnitudes = unary(:abs, a)
          largest = reduce(:reduce_max, magnitudes, [0, 1], false) # NaN if there is one
          lu = transposed(a)
          pivots, info = CUDA.lu(lu)
          return CUDA.full(shape, Float::NAN, a.dtype) unless largest.item.finite?
          return yield(lu, pivots) if info.item.zero?
          raise ArgumentError, "#{name}: singular matrix" unless singular

          CUDA.full(shape, singular, a.dtype)
        ensure
          CUDA.release(*[magnitudes, largest, lu, pivots, info].compact)
        end

        def identity(n, dtype)
          x = CUDA.full([n, n], 0, dtype)
          diagonal = CUDA.diagonal(x)
          one = CUDA.full([], 1, dtype)
          ones = CUDA.broadcast_to(one, [n])
          copy_into(diagonal, ones)
          CUDA.release(diagonal, one, ones)
          x
        end

        def cudnn!(name)
          return if CUDA.cudnn_version

          raise NotImplementedError, "the CUDA backend has no #{name}: maurograd_cuda was built without cuDNN. Install cuDNN, then build it again"
        end

        # What the pooling kernels take of a window over x: [H, W, KH, KW,
        # stride, padding, OH, OW].
        def window(x, kernel, stride, padding)
          raise ArgumentError, "x must be f32 or f64, got i32" if x.dtype == :i32
          raise ArgumentError, "x has #{x.ndim} dimensions" unless x.ndim == 4
          raise ArgumentError, "maxpool2d: input too large for i32 indices" if x.size > (2**31) - 1

          IR.check_window(kernel, stride, padding)
          out = x.shape.last(2).zip(kernel).map do |size, k|
            room = size + (2 * padding) - k
            raise ArgumentError, "the window (#{k}) is larger than the padded input (#{size + (2 * padding)})" if room.negative?

            (room / stride) + 1
          end
          [*x.shape.last(2), *kernel, stride, padding, *out]
        end

        # [maxpool2d's kernel, its gradient's].
        def pooling(dtype)
          @poolings[dtype] ||= begin
            library = Compiler.default.compile(Emitter.pooling(dtype))
            [library.function("mg_maxpool2d", [dtype], [dtype, :i32], 9), library.function("mg_maxpool2d_grad", [dtype, :i32], [dtype], 9)]
          end
        end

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

        # [the result for no elements, the kernels].
        def reduction(op, dtype)
          library = Compiler.default.compile(Emitter.reduction(op, dtype))
          functions = %w[first_partial first_result next_partial next_result].map { |name| library.function("mg_#{name}", [dtype], [dtype], 0) }
          return [0, functions] if op == :reduce_sum

          [(dtype == :i32) ? -2**31 : -Float::INFINITY, functions]
        end
      end
    end
  end
end
