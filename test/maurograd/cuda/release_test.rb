require "maurograd"
require "cuda_tests"
require "ir_gradcheck"
require "random_function"
require "training_models"

# Compiled plans release the GPU arrays they are done with
# (Kernels.release): no result may change by it, and nothing the caller has
# may be released. IR::Interpreter, which releases nothing, is the
# reference.
describe "Releasing arrays on CUDA" do
  include IRGradCheck
  include CUDATests
  include RandomFunction

  def ir = Maurograd::IR

  def lib = Maurograd::CUDA

  # The function's results, from the interpreter and from its plans; the
  # arguments must stay as they were, and usable.
  def expect_same(f, hosts)
    args = hosts.map { |h| cuda.from(h) }
    run = lambda do |runner|
      Maurograd.seed!(11)
      runner.call.map { |y| bits(y.to_host) }
    end
    want = run.call(-> { ir::Interpreter.run(f, args, backend: cuda) })
    plans = [ir::Executor.new(f, backend: cuda), lib::FusedExecutor.new(f)]
    plans.each { |plan| 2.times { expect(run.call(-> { plan.run(args) })).to be == want } }
    expect(args.map { |a| bits(a.to_host) }).to be == hosts.map { |h| bits(h) }
    plans
  end

  it "frees memory at once, or once no view shares it, and only once" do
    GC.disable # it would free other tests' arrays (TruffleRuby's still can)
    x = lib.full([1 << 20], 1, :f32)
    live = lib.memory[:live]
    view = lib.slice(x, 0, 2, 5)
    expect(lib.release(x, x)).to be_nil
    expect(live - lib.memory[:live]).to be < 4 << 20
    expect(view.to_host.to_a).to be == [1.0, 1.0, 1.0]
    lib.release(view)
    lib.release(view)
    expect(lib.memory[:live]).to be <= live - (4 << 20)
  ensure
    GC.enable
  end

  it "raises for the use of a released array" do
    x = lib.full([4], 1, :f32)
    lib.release(x)
    [-> { x + 1 }, -> { x.to_host }, -> { x.shape }, -> { lib.reshape(x, [2, 2]) }].each do |use|
      expect(&use).to raise_exception(lib::Error, message: be =~ /was released/)
    end
  end

  same = [
    [:cast, [[[2, 3], :normal]], {dtype: :f32}],
    [:reduce_sum, [[[2, 3], :normal]], {axes: []}],
    [:reduce_max, [[[2, 3], :normal]], {axes: []}],
    [:reshape, [[[2, 3], :normal]], {shape: [2, 3]}],
    [:transpose, [[[2, 3], :normal]], {perm: [0, 1]}],
    [:broadcast_to, [[[2, 3], :normal]], {shape: [2, 3]}],
    [:slice, [[[2, 3], :normal]], {axis: 0, start: 0, stop: 2}],
    [:pad, [[[2, 3], :normal]], {axis: 0, before: 0, after: 0}],
    [:concat, [[[2, 3], :normal]], {axis: 0}],
    [:one_hot, [[[5], [:indices, 4]]], {num_classes: 4}]
  ]

  it "gets arrays of their own from kernels, even where the result is the operand" do
    same.each_with_index do |(name, inputs, attrs), i|
      f = ir_function(name, inputs.map { |shape, kind| ir_input(shape, kind, :f32, i) }, attrs)
      args = inputs.map { |shape, kind| cuda.from(ir_input(shape, kind, :f32, i)) }
      y, = ir::Interpreter.run(f, args, backend: cuda)
      expect([name, args.any? { |a| a.equal?(y) }]).to be == [name, false]
    end
  end

  it "runs every op, and its gradient function, as the interpreter does" do
    missing = lib.cudnn_version ? [] : %i[conv2d conv_transpose2d conv2d_weight_grad]
    count = 0
    (IRGradCheck.cases + same).each_with_index do |(name, inputs, attrs), i|
      next if missing.include?(name)

      arrays = inputs.each_with_index.map { |(shape, kind), j| ir_input(shape, kind, :f32, (100 * i) + j) }
      f = ir_function(name, arrays, attrs)
      expect_same(f, arrays)
      count += 1
      next unless f.params.any? { |p| p.type.float? } && ir.registry.fetch(name).differentiable?

      cotangents = f.returns.each_with_index.map { |v, k| ir_input(v.shape, :normal, v.dtype, (100 * i) + 50 + k) }
      expect_same(ir.vjp(f), arrays + cotangents)
    end
    expect(count).to be > 60
  end

  it "keeps arguments and results, and what they share memory with" do
    f = ir::Builder.function(:f, x: ir.f32(2, 3), y: ir.f32(2, 3)) do |b, x, y|
      a = b.matmul(x, y, transpose_b: true)
      t = b.transpose(a, perm: [1, 0]) # shares a's memory, is returned
      s = b.reduce_sum(b.cast(x, dtype: :f32), axes: [], keepdims: false) # x, twice removed
      [t, b.matmul(s, y, transpose_b: true), x, b.slice(y, axis: 0, start: 0, stop: 1), b.reshape(b.matmul(a, a), shape: [4])]
    end
    plan, = expect_same(f, [ir_input([2, 3], :normal, :f32, 1), ir_input([2, 3], :normal, :f32, 2)])
    released = plan.source.scan(/k\.release\((.*)\)/).flat_map { |(ids)| ids.split(", ") }
    returned = plan.source.lines[-2].scan(/v\d+/)
    params = plan.function.params.map { |v| "v#{v.id}" }
    expect(released.uniq).to be == released
    expect(released).not.to be(:empty?)
    expect(released & (returned + params)).to be == []
  end

  it "computes random functions as the interpreter does" do
    30.times do |seed|
      rng = Random.new(1000 + seed)
      f = random_function(rng, :f32)
      expect_same(f, f.params.map { |p| host_array(random_values(rng, p.type.size), p.shape, :f32) })
    end
  end

  # A plan leaves no garbage but what the caller drops: here, nothing.
  TrainingModels::MODELS.each do |label, spec|
    it "leaves no garbage after the forward and backward pass of #{label}" do
      needs_cudnn if label.match?(/CNN|Conv/)
      model = spec[:build].call.to(:cuda)
      x = Maurograd::Tensor.new(ir_input(spec[:input], :normal, :f32, 1), backend: :cuda)
      y = Maurograd::Tensor.new(ir_input(*spec[:target], :f32, 2), backend: :cuda)
      step = Maurograd.compile(model) do |xs, ys|
        model.parameters.each(&:zero_grad)
        loss = spec[:loss].call(model.call(xs), ys)
        loss.backward
        loss
      end
      kept = 3.times.map { step.call(x, y) }
      GC.start
      GC.disable
      live = lib.memory[:live]
      loss = step.call(x, y)
      grown = lib.memory[:live] - live
      # What it returns: the loss, and the gradients (and BatchNorm2D's
      # statistics), in blocks of at least 256 bytes.
      results = [loss.data, *model.parameters.flat_map { |p| [p.data, p.grad] }, *model.state_dict.values]
      expect(grown).to be <= results.sum { |a| [a.size * 4 * 9 / 8, 256].max }
      expect(kept.last.item).to be(:finite?)
    ensure
      GC.enable
    end
  end
end
