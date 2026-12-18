require "ir_kernel_check"

# The random ops on each backend: shapes, dtypes, rough distributions, and
# reproducibility under Maurograd.seed!.
describe "IR random kernels" do
  include IRKernelCheck

  {"cpu f32" => [:cpu, :f32], "cpu f64" => [:cpu, :f64], "ruby f32" => [:ruby, :f32], "ruby f64" => [:ruby, :f64], "mlx f32" => [:mlx, :f32]}.each do |config, (backend, dtype)|
    it "draws normal, uniform and Bernoulli samples on #{config}" do
      skip_unless_backend(backend)
      normal = run_ir(backend, :random_normal, [], shape: [100, 100], dtype: dtype)
      uniform = host_values(run_ir(backend, :random_uniform, [], shape: [100, 100], dtype: dtype))
      bernoulli = host_values(run_ir(backend, :random_bernoulli, [], shape: [100, 100], p: 0.3, dtype: dtype))
      mean = ->(values) { values.sum / values.size }
      expect(normal.shape).to be == [100, 100]
      normal = host_values(normal)
      m = mean.call(normal)
      expect(m.abs).to be < 0.05
      expect((Math.sqrt(mean.call(normal.map { |v| (v - m)**2 })) - 1).abs).to be < 0.05
      expect([uniform.min >= 0, uniform.max < 1]).to be == [true, true]
      expect((mean.call(uniform) - 0.5).abs).to be < 0.02
      expect(bernoulli.all? { |v| v == 0 || v == 1 }).to be == true
      expect((mean.call(bernoulli) - 0.3).abs).to be < 0.02
      expect(run_ir(backend, :random_normal, [], shape: [], dtype: dtype).shape).to be == []
    end

    it "repeats its draws after Maurograd.seed! on #{config}" do
      skip_unless_backend(backend)
      draw = lambda do
        Maurograd.seed!(11)
        run_ir(backend, :random_normal, [], shape: [5], dtype: dtype)
      end
      expect(draw.call).to be == draw.call
    end
  end

  it "draws the same Dropout masks as the eager engine on the CPU" do
    Maurograd.seed!(3)
    eager = Maurograd::Backends::CPU.bernoulli([4, 5], 0.8)
    Maurograd.seed!(3)
    expect(run_ir(:cpu, :random_bernoulli, [], shape: [4, 5], p: 0.8)).to be == eager
  end

  it "has no f64 random arrays on MLX" do
    skip_unless_backend(:mlx)
    expect { run_ir(:mlx, :random_normal, [], shape: [2], dtype: :f64) }.to raise_exception(NotImplementedError, message: be =~ /not f64/)
  end
end
