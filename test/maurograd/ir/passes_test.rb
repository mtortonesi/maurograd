require "ir_gradcheck"

# IR::Passes: each rewrite, the rewrites that must not happen (they would
# change a bit), and whole functions optimized against the originals, bit
# for bit.
describe Maurograd::IR::Passes do
  include IRGradCheck

  ir = Maurograd::IR
  passes = Maurograd::IR::Passes

  # Values with edges: signed zeros, infinities, NaN.
  edgy = [-0.0, 0.0, 1.5, -2.25, Float::INFINITY, -Float::INFINITY, Float::NAN, 3.0e-39]

  # A function's results as shapes and bit patterns (NaN equals NaN, -0.0
  # differs from 0.0), the generator seeded alike for each run.
  def outputs(function, arrays, backend)
    Maurograd.seed!(5)
    bk = Maurograd::Backends.fetch(backend)
    Maurograd::IR::Interpreter.run(function, arrays.map { |a| bk.from(a) }, backend: bk).map do |o|
      [o.shape, host_values(bk.to_host(o)).map { |v| v.is_a?(Float) ? [v].pack("G") : v }]
    end
  end

  # The optimized function gives the original's results, bit for bit.
  def preserved(function, optimized, arrays, backends: %i[cpu ruby])
    backends.each do |backend|
      expect(outputs(optimized, arrays, backend)).to be == outputs(function, arrays, backend)
    end
  end

  def ops(function) = function.body.map(&:name)

  let(:x) { host_array(edgy, [2, 4]) }

  with "canonicalize" do
    it "removes ops that return their operand" do
      t = ir.f32(2, 4)
      f = ir::Builder.function(:f, x: t) do |b, x|
        one = b.constant(value: 1.0)
        nzero = b.constant(value: -0.0)
        pzero = b.constant(value: 0.0)
        [b.reshape(x, shape: [2, 4]), b.broadcast_to(x, shape: [2, 4]), b.cast(x, dtype: :f32), b.transpose(x, perm: [0, 1]),
          b.mul(x, one), b.mul(b.broadcast_to(one, shape: [2, 4]), x), b.div(x, one),
          b.add(x, nzero), b.add(b.broadcast_to(nzero, shape: [4]), x), b.sub(x, pzero), b.neg(b.neg(x))]
      end
      g = passes.dce(passes.canonicalize(f))
      expect(g.body).to be == []
      expect(g.returns.map(&:id).uniq).to be == [g.params.first.id]
      preserved(f, g, [x])
    end

    it "keeps the ones that would change a bit or a type" do
      f = ir::Builder.function(:f, x: ir.f32(2, 4), n: ir.i32(3)) do |b, x, n|
        [b.add(x, b.constant(value: 0.0)), # -0.0 + 0.0 is 0.0
          b.sub(x, b.constant(value: -0.0)), # -0.0 - -0.0 is 0.0
          b.mul(b.reshape(x, shape: [2, 4, 1]), b.broadcast_to(b.constant(value: 1.0), shape: [1, 1, 3])), # broadcasts
          b.cast(x, dtype: :f64), b.reshape(x, shape: [4, 2]), b.transpose(x, perm: [1, 0]),
          b.add(n, b.constant(value: 1, dtype: :i32)), b.mul(x, b.constant(value: 2.0))]
      end
      g = passes.dce(passes.canonicalize(f))
      expect(ops(g).tally).to be == ops(f).tally
      preserved(f, g, [x, host_array([1, -2, 3], [3], :i32)])
    end

    it "removes integer additions and subtractions of 0, and multiplications by 1" do
      f = ir::Builder.function(:f, n: ir.i32(3)) do |b, n|
        zero = b.constant(value: 0, dtype: :i32)
        one = b.constant(value: 1, dtype: :i32)
        [b.add(zero, n), b.sub(n, zero), b.mul(n, one)]
      end
      g = passes.dce(passes.canonicalize(f))
      expect(g.body).to be == []
      preserved(f, g, [host_array([1, -2, 3], [3], :i32)])
    end

    it "merges chains of reshapes, broadcasts and transposes" do
      f = ir::Builder.function(:f, x: ir.f32(2, 3, 4)) do |b, x|
        c = b.constant(value: 2.5)
        [b.reshape(b.reshape(x, shape: [6, 4]), shape: [3, 8]),
          b.broadcast_to(b.broadcast_to(b.reshape(x, shape: [2, 1, 3, 4]), shape: [2, 5, 3, 4]), shape: [7, 2, 5, 3, 4]),
          b.transpose(b.transpose(x, perm: [1, 2, 0]), perm: [2, 0, 1]),
          b.transpose(b.transpose(x, perm: [1, 2, 0]), perm: [1, 0, 2]),
          b.broadcast_to(b.reshape(b.broadcast_to(c, shape: [2]), shape: [1, 2, 1]), shape: [3, 2, 4])]
      end
      g = passes.dce(passes.canonicalize(passes.canonicalize(f)))
      expect(ops(g)).to be == %i[constant reshape reshape broadcast_to transpose broadcast_to]
      expect(g.body[4].attrs[:perm]).to be == [2, 1, 0]
      preserved(f, g, [ir_input([2, 3, 4], :normal, :f32, 1)])
    end
  end

  with "fold_constants" do
    it "computes exact elementwise ops on constants with the backend's kernels" do
      f = ir::Builder.function(:f) do |b|
        a = b.broadcast_to(b.constant(value: 0.1), shape: [2, 3])
        c = b.constant(value: 3.0)
        [b.div(b.add(a, c), b.constant(value: 7.0)), b.neg(b.constant(value: 0.0)), b.maximum(c, b.constant(value: -1.0)),
          b.greater(a, c), b.cast(b.mul(c, c), dtype: :i32), b.sub(b.constant(value: 7, dtype: :i32), b.constant(value: 9, dtype: :i32)),
          b.cast(b.constant(value: 0.1), dtype: :f64)]
      end
      g = passes.dce(passes.fold_constants(f, backend: :cpu))
      expect(ops(g).uniq).to be == %i[constant broadcast_to]
      # 0.1 rounded to f32, then cast to f64.
      expect(g.body.find { |o| o.attrs[:dtype] == :f64 }.attrs[:value]).to be == [0.1].pack("e").unpack1("e")
      preserved(f, g, [], backends: [:cpu])

      # The Ruby backend keeps 0.1 + 3.0 in double: a constant can't hold it.
      g = passes.dce(passes.fold_constants(f, backend: :ruby))
      expect(ops(g) - %i[constant broadcast_to]).to be == %i[add div]
      preserved(f, g, [], backends: [:ruby])

      if IRKernelCheck.mlx?
        # MLX has no f64: that cast stays, to fail as it would.
        g = passes.dce(passes.fold_constants(f, backend: :mlx))
        expect(ops(g) - %i[constant broadcast_to]).to be == %i[cast]
      end
    end

    it "leaves ops whose results depend on how a backend computes them, NaN results and non-constants" do
      f = ir::Builder.function(:f, x: ir.f32(2)) do |b, x|
        c = b.constant(value: 0.5)
        [b.exp(c), b.log(c), b.tanh(c), b.sqrt(c), b.pow(c, exponent: 3), b.div(b.constant(value: 0.0), b.constant(value: 0.0)), b.add(x, c),
          b.reduce_sum(b.broadcast_to(c, shape: [5]), axes: [0])]
      end
      g = passes.fold_constants(f, backend: :cpu)
      expect(ops(g)).to be == ops(f)
    end
  end

  with "cse and dce" do
    it "merges identical operations, never random ones" do
      f = ir::Builder.function(:f, x: ir.f32(3)) do |b, x|
        [b.exp(x), b.exp(x), b.add(b.exp(x), b.constant(value: 1.0)), b.add(b.exp(x), b.constant(value: 1.0)),
          b.reduce_sum(x, axes: [0]), b.reduce_sum(x, axes: [0], keepdims: true),
          b.random_normal(shape: [3]), b.random_normal(shape: [3])]
      end
      g = passes.cse(f)
      expect(ops(g).tally).to be == {exp: 1, constant: 1, add: 1, reduce_sum: 2, random_normal: 2}
      expect(g.returns[0]).to be == g.returns[1]
      expect(g.returns[6]).not.to be == g.returns[7]
      preserved(f, g, [host_array([0.5, -1.0, 2.0], [3])])
    end

    it "removes unused operations, but keeps random ones, which later draws depend on" do
      f = ir::Builder.function(:f, x: ir.f32(3)) do |b, x|
        b.exp(b.tanh(x))
        b.random_uniform(shape: [4])
        b.add(x, b.random_normal(shape: [3]))
      end
      g = passes.dce(f)
      expect(ops(g)).to be == %i[random_uniform random_normal add]
      preserved(f, g, [host_array([0.5, -1.0, 2.0], [3])])
    end
  end

  with "optimize" do
    it "runs the passes to a fixed point" do
      f = ir::Builder.function(:f, x: ir.f32(2, 3)) do |b, x|
        one = b.mul(b.constant(value: 0.5), b.constant(value: 2.0)) # folds to 1, then x * 1 goes
        y = b.mul(x, b.broadcast_to(one, shape: [2, 3]))
        [b.add(b.reshape(y, shape: [2, 3]), b.exp(x)), b.add(y, b.exp(x))]
      end
      g = passes.optimize(f, backend: :cpu)
      expect(ops(g)).to be == %i[exp add]
      expect(passes.same?(passes.optimize(g, backend: :cpu), g)).to be == true
      preserved(f, g, [ir_input([2, 3], :normal, :f32, 2)])
    end

    # Every gradient rule's function and its IR.vjp function, optimized.
    IRGradCheck.cases.each_with_index do |(name, inputs, attrs, dtype), i|
      it "preserves #{name} #{inputs.map(&:first).inspect} #{attrs.inspect unless attrs.empty?} and its gradient function".squeeze(" ") do
        backends = %i[cpu ruby]
        backends << :mlx if IRKernelCheck.mlx? && attrs[:dtype] != :f64
        backends.each do |backend|
          dt = (backend == :mlx) ? :f32 : (dtype || :f64)
          arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, dt, (100 * i) + j) }
          f = Maurograd::IR.vjp(ir_function(name, arrays, attrs))
          cotangents = f.params.drop(arrays.size).each_with_index.map do |p, k|
            ir_input(p.shape, p.type.float? ? :normal : [:indices, 3], p.dtype, (100 * i) + 50 + k)
          end
          g = passes.optimize(f, backend: backend)
          expect(g.body.size).to be <= f.body.size
          preserved(f, g, arrays + cotangents, backends: [backend])
        end
      end
    end
  end
end
