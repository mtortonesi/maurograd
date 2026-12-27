module Maurograd
  module CUDA
    # A fused kernel (Codegen::Kernel: a chain of elementwise ops, and
    # reductions of its values) on the GPU, planned as a few launches and
    # then run, by the extension, as often as needed.
    #
    # The launches:
    # - one computes every elementwise output, a thread per element;
    # - for each set of axes the kernel reduces over, one computes the
    #   values to reduce and reduces them, 256 to a thread, as CUDA.reduce
    #   does, without writing them out first; where they need an output of
    #   the first launch, they read it instead of computing it again;
    # - sums of more than 256 elements then add up the partial results, with
    #   the kernels CUDA.reduce uses, in the same order: so with the same
    #   result.
    #
    # Compiling a source takes some 40 ms, so sources say what a kernel
    # computes and how its arrays are stepped through (how many axes are
    # left once merged, which arrays are contiguous, which move together),
    # but no size, stride or constant. Kernels alike but for those share
    # one: the updates of all of a model's parameters, for instance.
    class Fusion
      # Elements a thread reduces (CHUNK in ext/maurograd_cuda/kernel.c,
      # whose order of summation this keeps).
      CHUNK = 256

      CTYPES = Codegen::Expressions::CTYPES
      SIZES = {f32: 4, f64: 8, i32: 4}.freeze
      private_constant :CTYPES, :SIZES

      # A launch: the source of its kernel (or, for the passes over partial
      # results, its Function), threads, pointers ([array, byte offset]) and
      # the bytes that follow them.
      Launch = Struct.new(:source, :threads, :pointers, :rest)

      # What Fusion.new takes, but for the compiled kernels.
      #
      # - inputs: [dtype, shape, strides] each;
      # - outputs, temporaries: [dtype, shape] each;
      # - launches: Launch each.
      Plan = Struct.new(:inputs, :outputs, :temporaries, :launches)

      # The kernels' name in their sources.
      NAME = "mg_fused"

      # Plans kernels and compiles what they need, several at a time.
      #
      # @param kernels [Array<Codegen::Kernel>]
      # @param compiler [Compiler]
      # @return [Array<Fusion, nil>] nil for a kernel with nothing to
      #   compute (no elements), or that takes too many arguments
      # @raise [CompileError]
      def self.build(kernels, compiler: Compiler.default)
        plans = kernels.map { |kernel| plan(kernel) }
        sources = plans.compact.flat_map { |p| p.launches.map(&:source) }.grep(String).uniq
        functions = sources.zip(compiler.compile_all(sources)).to_h { |source, library| [source, library.function(NAME, [], [], 0)] }
        plans.map do |p|
          p && new(p.inputs, p.outputs, p.temporaries, p.launches.map { |l| [functions.fetch(l.source, l.source), l.threads, l.pointers, l.rest] })
        end
      end

      # The launches that compute a kernel.
      #
      # @param kernel [Codegen::Kernel]
      # @return [Plan, nil] (see .build)
      def self.plan(kernel) = Planner.new(kernel).plan

      # Plans one kernel.
      class Planner
        # A value a launch reads from memory: the array's index (inputs,
        # then outputs), its offset in elements, and its strides along the
        # kernel's axes.
        Leaf = Struct.new(:array, :dtype, :offset, :strides)

        # @param kernel [Codegen::Kernel]
        def initialize(kernel)
          @kernel = kernel
          @shape = kernel.shape
        end

        # @return [Plan, nil]
        def plan
          return nil if @kernel.size.zero?

          @temporaries = []
          @launches = []
          written, reduced = @kernel.outputs.partition { |v| v.kind == :op }
          @written = {}
          map(written) unless written.empty?
          strides = Codegen::Kernel.contiguous_strides(@shape)
          @written = written.to_h { |v| [v.id, Leaf.new(slot(v), v.dtype, 0, broadcast(@shape, strides))] }
          reduced.group_by { |v| v.attrs[:axes] }.each { |axes, values| reduce(axes, values) }
          return nil if @launches.any? { |l| (8 * l.pointers.size) + l.rest.bytesize > Fusion::MAX_ARGUMENTS }

          Plan.new(@kernel.inputs.map(&:to_a), @kernel.outputs.map { |v| [v.dtype, v.shape] }, @temporaries, @launches)
        end

        private

        # The index of an output among the arrays.
        def slot(output) = @kernel.inputs.size + @kernel.outputs.index { |v| v.equal?(output) }

        # Strides along the kernel's axes, 0 where the array is broadcast.
        def broadcast(shape, strides)
          lead = @shape.size - shape.size
          ::Array.new(@shape.size) { |i| (i < lead || shape[i - lead] == 1) ? 0 : strides[i - lead] }
        end

        # The statements that compute the values, from the leaves they read
        # (declared as x<n>), as [statements, leaves, params, name of each
        # value].
        def compute(values)
          needed = {}
          visit = lambda do |v|
            next if needed[v.id]

            needed[v.id] = v
            v.operands.each(&visit) if v.kind == :op && !@written.key?(v.id)
          end
          values.each(&visit)

          lines = []
          leaves = []
          params = []
          names = {}
          param = lambda do |value, dtype|
            params << value
            "(#{CTYPES[dtype]})a.params[#{params.size - 1}]"
          end
          needed.values.sort_by(&:id).each do |v|
            if v.kind == :literal
              lines << "const #{CTYPES[v.dtype]} v#{lines.size} = #{param.call(v.attrs[:value], v.dtype)};"
            elsif v.kind == :view || @written.key?(v.id)
              leaf = @written[v.id] || Leaf.new(v.input, v.dtype, v.offset, broadcast(v.shape, v.strides))
              index = leaves.index(leaf) || leaves.push(leaf).size - 1
              names[v.id] = "x#{index}"
              next
            else
              # Expressions names pow's exponent after its value's id.
              numbered = v.dup.tap { |w| w.id = lines.size }
              code = Emitter.expression(numbered, v.operands.map { |x| names.fetch(x.id) })
              code = code.sub("pe#{lines.size}") { param.call(v.attrs[:exponent], v.dtype) }
              lines << "const #{CTYPES[v.dtype]} v#{lines.size} = #{code};"
            end
            names[v.id] = "v#{lines.size - 1}"
          end
          [lines, leaves, params, values.map { |v| names.fetch(v.id) }]
        end

        # Drops axes of size 1, and merges those that every array steps
        # through as one.
        #
        # @return [Array(Array<Integer>, Array<Array<Integer>>)] the shape
        #   left, and each array's strides along it
        def merge(axes, strides)
          shape = []
          merged = strides.map { [] }
          axes.each do |i|
            size = @shape[i]
            next if size == 1

            if !shape.empty? && strides.zip(merged).all? { |s, m| m.last == s[i] * size }
              shape[-1] *= size
              merged.zip(strides) { |m, s| m[-1] = s[i] }
            else
              shape << size
              merged.zip(strides) { |m, s| m << s[i] }
            end
          end
          [shape, merged]
        end

        # Queues the launch computing the elementwise outputs.
        def map(outputs)
          lines, leaves, params, names = compute(outputs)
          contiguous = broadcast(@shape, Codegen::Kernel.contiguous_strides(@shape))
          shape, (whole, *strides) = merge((0...@shape.size).to_a, [contiguous, *leaves.map(&:strides)])
          # Arrays that move alike share an index; a contiguous one's is the
          # thread's.
          walks = strides.uniq.reject { |s| s == whole || s.all?(&:zero?) }
          at = strides.map do |s|
            next "i" if s == whole

            s.all?(&:zero?) ? "0" : "at#{walks.index(s)}"
          end

          steps = []
          unless walks.empty?
            steps << "mg_int rest = i, index;"
            walks.each_index { |w| steps << "mg_int at#{w} = 0;" }
            (shape.size - 1).downto(0) do |d|
              steps << if d.zero?
                "index = rest;"
              else
                "index = rest % a.shape[#{d}]; rest /= a.shape[#{d}];"
              end
              walks.each_index { |w| steps << "at#{w} += index * a.strides[#{w}][#{d}];" }
            end
          end
          fields = ["mg_int n;"]
          rest = [@kernel.size]
          unless walks.empty?
            fields << "mg_int shape[#{shape.size}], strides[#{walks.size}][#{shape.size}];"
            rest.concat(shape, walks.flatten)
          end
          body = [
            "const mg_int i = (mg_int)blockIdx.x * blockDim.x + threadIdx.x;",
            "if (i >= a.n) return;",
            *steps, *reads(leaves, outputs.size, at), *lines,
            *outputs.each_with_index.map { |v, k| "((#{CTYPES[v.dtype]} *)a.arrays[#{k}])[i] = #{names[k]};" }
          ]
          launch(@kernel.size, outputs.map { |v| slot(v) }, leaves, fields, rest, params, body)
        end

        # Queues the launches reducing values over axes.
        def reduce(axes, outputs)
          kept_axes = (0...@shape.size).to_a - axes
          count = axes.inject(1) { |n, i| n * @shape[i] }
          kept = @kernel.size / count
          chunks = (count + CHUNK - 1) / CHUNK
          whole = chunks == 1

          lines, leaves, params, names = compute(outputs.map { |v| v.operands.first })
          # As one, so that arrays that move alike along all axes do so
          # along both parts.
          all = leaves.map(&:strides).uniq
          outer, outer_strides = merge(kept_axes, all)
          inner, inner_strides = merge(axes, all)
          walks = outer_strides.zip(inner_strides).uniq
          at = leaves.map do |leaf|
            k = all.index(leaf.strides)
            "at#{walks.index([outer_strides[k], inner_strides[k]])}"
          end

          accumulators = outputs.map { |v| Emitter.accumulator(v.op, v.operands.first.dtype) }
          results = outputs.map { |v| whole ? slot(v) : temporary(Ops.partial_dtype(v.op, v.dtype), kept * chunks) }
          body = [
            "const mg_int thread = (mg_int)blockIdx.x * blockDim.x + threadIdx.x;",
            "if (thread >= a.threads) return;",
            "mg_int rest = thread / a.chunks, start = (thread % a.chunks) * #{CHUNK}, index;",
            "const mg_int left = a.count - start, n = left < #{CHUNK} ? left : #{CHUNK};",
            *walks.each_index.map { |w| "mg_int at#{w} = 0;" },
            *(outer.size - 1).downto(0).flat_map do |d|
              ["index = rest % a.outer[#{d}]; rest /= a.outer[#{d}];", *walks.each_index.map { |w| "at#{w} += index * a.outer_strides[#{w}][#{d}];" }]
            end,
            *(inner.size - 1).downto(0).flat_map do |d|
              ["mg_int i#{d} = start % a.inner[#{d}]; start /= a.inner[#{d}];", *walks.each_index.map { |w| "at#{w} += i#{d} * a.inner_strides[#{w}][#{d}];" }]
            end,
            *accumulators.each_with_index.map { |(type, _), k| "#{type} r#{k} = 0;" },
            "for (mg_int i = 0;;) {",
            *[
              *reads(leaves, outputs.size, at), *lines,
              *accumulators.each_with_index.map do |(type, step), k|
                "{ const #{type} x = (#{type})#{names[k]}, r = r#{k}; r#{k} = i == 0 ? x : (#{step}); }"
              end,
              "if (++i == n) break;",
              *advance(inner.size - 1, walks.size)
            ].map { |line| "  #{line}" },
            "}",
            *outputs.each_with_index.map do |v, k|
              type = whole ? CTYPES[v.dtype] : accumulators[k].first
              "((#{type} *)a.arrays[#{k}])[thread] = (#{type})r#{k};"
            end
          ]
          fields = ["mg_int threads, count, chunks;"]
          rest = [kept * chunks, count, chunks]
          {outer: [outer, walks.map(&:first)], inner: [inner, walks.map(&:last)]}.each do |name, (sizes, strides)|
            next if sizes.empty?

            fields << "mg_int #{name}[#{sizes.size}], #{name}_strides[#{walks.size}][#{sizes.size}];"
            rest.concat(sizes, strides.flatten)
          end
          launch(kept * chunks, results, leaves, fields, rest, params, body)
          outputs.zip(results) { |v, partial| finish(v, partial, kept, chunks) } unless whole
        end

        # Steps to the next element along the reduced axes, from axis d in.
        def advance(d, walks)
          return [] if d.negative?

          step = (0...walks).map { |w| "at#{w} += a.inner_strides[#{w}][#{d}];" }
          return step if d.zero?

          back = (0...walks).map { |w| "at#{w} -= i#{d} * a.inner_strides[#{w}][#{d}];" }
          [*step, "if (++i#{d} == a.inner[#{d}]) {", *[*back, "i#{d} = 0;", *advance(d - 1, walks)].map { |line| "  #{line}" }, "}"]
        end

        # Queues the passes over partial results, [kept, count] of them,
        # until there is one per element of the output (as CUDA.reduce).
        def finish(output, from, kept, count)
          dtype = output.dtype
          partial, last = Ops.partial_reductions(output.op, dtype)
          loop do
            chunks = (count + CHUNK - 1) / CHUNK
            whole = chunks == 1
            to = whole ? slot(output) : temporary(Ops.partial_dtype(output.op, dtype), kept * chunks)
            axis = ->(size, stride) { (size == 1) ? [0] * 17 : [1, size, *[0] * 7, stride, *[0] * 7] }
            rest = [kept, count, CHUNK, chunks, *axis.call(kept, count), *axis.call(count, 1)]
            @launches << Launch.new(whole ? last : partial, kept * chunks, [[from, 0], [to, 0]], rest.pack("q*"))
            return if whole

            from = to
            count = chunks
          end
        end

        # A new temporary array's index.
        def temporary(dtype, size)
          @temporaries << [dtype, [size]]
          @kernel.inputs.size + @kernel.outputs.size + @temporaries.size - 1
        end

        def reads(leaves, first, at)
          leaves.each_with_index.map { |leaf, k| "const #{CTYPES[leaf.dtype]} x#{k} = ((const #{CTYPES[leaf.dtype]} *)a.arrays[#{first + k}])[#{at[k]}];" }
        end

        def launch(threads, results, leaves, fields, integers, params, body)
          fields += ["double params[#{params.size}];"] unless params.empty?
          source = <<~C
            #{Emitter::PRELUDE}
            struct mg_args {
              void *arrays[#{results.size + leaves.size}];
              #{fields.join("\n  ")}
            };

            extern "C" __global__ void #{NAME}(mg_args a)
            {
              #{body.join("\n  ")}
            }
          C
          pointers = results.map { |array| [array, 0] } + leaves.map { |l| [l.array, l.offset * SIZES.fetch(l.dtype)] }
          @launches << Launch.new(source, threads, pointers, integers.pack("q*") + params.map(&:to_f).pack("d*"))
        end
      end
      private_constant :Planner
    end
  end
end
