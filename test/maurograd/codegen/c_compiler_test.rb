require "maurograd"
require "tmpdir"
require "rbconfig"

# Generated kernels: C source compiled at runtime (Codegen::CCompiler),
# loaded into the CPU backend (CPU::Library, CPU::Kernel).
describe Maurograd::Codegen::CCompiler do
  # Kernels of the generated signature: void k(char **buffers, const int64_t *sizes).
  let(:source) do
    <<~C
      #include <stdint.h>
      void add_f32(char **b, const int64_t *n) {
        const float *x = (const float *)b[0], *y = (const float *)b[1];
        float *z = (float *)b[2];
        for (int64_t i = 0; i < n[0]; i++) z[i] = x[i] + y[i];
      }
      void split_i32(char **b, const int64_t *n) {
        const int32_t *x = (const int32_t *)b[0];
        int32_t *lo = (int32_t *)b[1], *hi = (int32_t *)b[2];
        for (int64_t i = 0; i < n[0]; i++) { lo[i] = x[i] % (int32_t)n[1]; hi[i] = x[i] / (int32_t)n[1]; }
      }
      void sizes(char **b, const int64_t *n) {
        int32_t *y = (int32_t *)b[0];
        for (int i = 0; i < 3; i++) y[i] = (int32_t)n[i];
      }
    C
  end

  def around(&block)
    Dir.mktmpdir("maurograd-kernels-") do |dir|
      @dir = dir
      super
    end
  end

  let(:compiler) { subject.new(cache_dir: @dir) }
  def array(values, dtype = :f32) = Maurograd::CPU.array(values, dtype)

  def cached = Dir.children(@dir).sort

  it "compiles C source into kernels that run on CPU arrays, returning fresh outputs" do
    add = compiler.compile(source).kernel("add_f32")
    x = array([1.0, 2.0, 3.0])
    out = add.call([x, array([10.0, 20.0, 30.0])], [[:f32, [3]]], [3])
    expect(out.size).to be == 1
    expect(out[0].to_a).to be == [11.0, 22.0, 33.0]
    expect(out[0].dtype).to be == :f32
    expect(out[0].shape).to be == [3]
    expect(x.to_a).to be == [1.0, 2.0, 3.0]
  end

  it "gives a kernel several outputs, of any shape and dtype, and its sizes as int64" do
    library = compiler.compile(source)
    lo, hi = library.kernel("split_i32").call([array([7, 12, 25, 3], :i32)], [[:i32, [2, 2]], [:i32, [4]]], [4, 5])
    expect([lo.shape, lo.to_a]).to be == [[2, 2], [[2, 2], [0, 3]]]
    expect(hi.to_a).to be == [1, 2, 5, 0]
    big = 2**40 + 7
    expect(library.kernel("sizes").call([], [[:i32, [3]]], [1, -2, big])[0].to_a).to be == [1, -2, big & 0xFFFF_FFFF]
  end

  it "calls libm for constants too, as the backend does, rather than computing them while compiling" do
    # GCC rounds the constants it computes correctly, glibc's log1pf(-0.21f)
    # is a bit off: one backend, two results.
    values = [-0.21, -0.35, 0.4, 0.7]
    calls = values.each_with_index.map { |v, i| "y[#{i}] = log1pf(#{v}f);" }
    constants = "#include <math.h>\n#include <stdint.h>\nvoid k(char **b, const int64_t *n) { float *y = (float *)b[0]; #{calls.join(" ")} }\n"
    got = compiler.compile(constants).kernel("k").call([], [[:f32, [4]]], [4])[0].to_a
    # One element at a time: libm, also where the backend has vForce.
    expect(got).to be == values.map { |v| Maurograd::CPU.log1p(array([v])).to_a.first }
  end

  it "reads views at their first element" do
    x = Maurograd::CPU.slice(array([0.0, 1.0, 2.0, 3.0, 4.0]), 0, 2, 5)
    out = compiler.compile(source).kernel("add_f32").call([x, x], [[:f32, [3]]], [3])
    expect(out[0].to_a).to be == [4.0, 6.0, 8.0]
  end

  it "caches the library on disk, with its source, and loads it from there in another compiler" do
    path = compiler.path_for(source)
    compiler.compile(source)
    expect(File.exist?(path)).to be == true
    expect(File.read(path.sub(/\.[^.]+\z/, ".c"))).to be == source
    expect(cached.size).to be == 2

    # No compiler: only the cache can give it the library.
    without = subject.new(command: [File.join(@dir, "no-such-cc")], cache_dir: @dir)
    expect(without.available?).to be == false
    expect(without.path_for(source)).not.to be == path # the compiler is part of the key
    offline = subject.new(cache_dir: @dir)
    mtime = File.mtime(path)
    expect(offline.compile(source).path).to be == path
    expect(File.mtime(path)).to be == mtime
  end

  it "gives the same library for the same source, another for other source or flags" do
    a = compiler.compile(source)
    expect(compiler.compile(source).equal?(a)).to be == true
    expect(compiler.compile(source + "\n").path).not.to be == a.path
    o3 = subject.new(flags: subject::FLAGS.map { |f| (f == "-O2") ? "-O3" : f }, cache_dir: @dir)
    expect(o3.path_for(source)).not.to be == a.path
  end

  it "raises CompileError with the compiler's message for source that doesn't compile, caching nothing" do
    expect { compiler.compile("void k(char **b, const int64_t *n) { undeclared(); }") }.to raise_exception(Maurograd::Codegen::CompileError, message: be =~ /undeclared/)
    expect(cached).to be == []
  end

  it "raises CompileError without a compiler" do
    missing = subject.new(command: "/nonexistent/cc -O2", cache_dir: @dir)
    expect(missing.command).to be == ["/nonexistent/cc", "-O2"]
    expect(missing.available?).to be == false
    expect { missing.compile(source) }.to raise_exception(Maurograd::Codegen::CompileError, message: be =~ /no C compiler.*MAUROGRAD_CC/)
  end

  it "survives processes compiling the same source at once" do
    lib = File.expand_path("../../../lib", __dir__)
    script = <<~RUBY
      require "maurograd"
      out = Maurograd::Codegen::CCompiler.new(cache_dir: ARGV[0]).compile(File.read(ARGV[1])).kernel("add_f32")
        .call([Maurograd::CPU.array([1.0], :f32), Maurograd::CPU.array([2.0], :f32)], [[:f32, [1]]], [1])
      exit(out[0].to_a == [3.0] ? 0 : 1)
    RUBY
    statuses = Dir.mktmpdir do |work|
      src = File.join(work, "kernels.c")
      File.write(src, source)
      run = ->(i) { Process.spawn(RbConfig.ruby, "-I", lib, "-e", script, @dir, src, err: File.join(work, "err#{i}")) }
      pids = Array.new(4) { |i| run.call(i) }
      pids.each_with_index.map do |pid, i|
        status = Process.wait2(pid)[1]
        # TruffleRuby processes started at once occasionally crash on
        # startup (an internal error, without Maurograd's code involved):
        # such a process runs again.
        status = Process.wait2(run.call(i))[1] if !status.success? && File.read(File.join(work, "err#{i}")).include?("internal exception escaped out of the interpreter")
        status
      end
    end
    expect(statuses.map(&:success?)).to be == [true] * 4
    expect(cached.size).to be == 2 # the library and its source; no build directories left
  end

  it "takes its defaults from the environment" do
    saved = ENV.to_h.slice("MAUROGRAD_CC", "MAUROGRAD_CACHE_DIR", "XDG_CACHE_HOME")
    ENV["MAUROGRAD_CC"] = "my-cc -m64"
    ENV.delete("MAUROGRAD_CACHE_DIR")
    ENV["XDG_CACHE_HOME"] = "/x"
    expect(subject.default_command).to be == ["my-cc", "-m64"]
    expect(subject.default_cache_dir).to be == "/x/maurograd/kernels"
    ENV["MAUROGRAD_CACHE_DIR"] = "/y"
    expect(subject.default_cache_dir).to be == "/y"
    ENV.delete("MAUROGRAD_CC")
    expect(subject.default_command).to be == Shellwords.split(RbConfig::CONFIG["CC"])
  ensure
    %w[MAUROGRAD_CC MAUROGRAD_CACHE_DIR XDG_CACHE_HOME].each { |k| saved.key?(k) ? (ENV[k] = saved[k]) : ENV.delete(k) }
  end
end

describe Maurograd::CPU::Library do
  def around(&block)
    Dir.mktmpdir("maurograd-kernels-") do |dir|
      @compiler = Maurograd::Codegen::CCompiler.new(cache_dir: dir)
      super
    end
  end

  let(:source) { "#include <stdint.h>\nvoid one(char **b, const int64_t *n) { *(float *)b[0] = 1.0f; }\n" }

  it "raises CPU::LoadError for a missing file or kernel" do
    expect { Maurograd::CPU::Library.open("/nonexistent/k.so") }.to raise_exception(Maurograd::CPU::LoadError)
    library = @compiler.compile(source)
    expect { library.kernel("two") }.to raise_exception(Maurograd::CPU::LoadError, message: be =~ /no kernel two/)
    expect(library.kernel(:one).name).to be == "one"
  end

  it "keeps a library open while its kernels live" do
    kernel = Maurograd::CPU::Library.open(@compiler.path_for(source).tap { @compiler.compile(source) }).kernel("one")
    @compiler = nil
    3.times { GC.start }
    expect(kernel.call([], [[:f32, []]], [])[0].to_a).to be == 1.0
    expect(kernel.library.path).to be =~ /\.#{RbConfig::CONFIG["DLEXT"]}\z/
  end

  it "binds a kernel to its layouts, which every call checks (CPU::BoundKernel)" do
    add = @compiler.compile("#include <stdint.h>\nvoid add(char **b, const int64_t *n) { for (int i = 0; i < 6; i++) ((float *)b[2])[i] = ((float *)b[0])[i * 2 % 6 + i * 2 / 6] + ((float *)b[1])[0]; }\n").kernel("add")
    # x: [2, 3] read through transposed strides [1, 2]; y: [1, 1], any strides.
    bound = add.bind([[:f32, [2, 3], [1, 2]], [:f32, [1, 1], [0, 0]]], [[:f32, [2, 3]]])
    expect(bound.kernel).to be_equal(add)
    x = Maurograd::CPU.transpose(Maurograd::CPU.reshape(Maurograd::CPU.array([0.0, 1, 2, 3, 4, 5], :f32), [3, 2]), [1, 0])
    y = Maurograd::CPU.reshape(Maurograd::CPU.array([10.0], :f32), [1, 1])
    expect(bound.accepts?([x, y])).to be == true
    out = bound.call([x, y])
    expect(out.map(&:shape)).to be == [[2, 3]]
    expect(out[0].to_a).to be == [[10.0, 12.0, 14.0], [11.0, 13.0, 15.0]]
    contiguous = Maurograd::CPU.reshape(Maurograd::CPU.array([0.0, 1, 2, 3, 4, 5], :f32), [2, 3])
    [[contiguous, y], [x], [x, y, y], [Maurograd::CPU.cast(x, :f64), y], [x, Maurograd::CPU.array([10.0], :f32)], [x, 1.0]].each do |inputs|
      expect(bound.accepts?(inputs)).to be == false
      expect(bound.call(inputs)).to be_nil
    end
    expect { add.bind([[:f32, [2, 3]]], []) }.to raise_exception(ArgumentError, message: be =~ /\[dtype, shape, strides\]/)
    expect { add.bind([[:f32, [2, 3], [1]]], []) }.to raise_exception(ArgumentError, message: be =~ /strides/)
    expect { add.bind([], [[:f32]]) }.to raise_exception(ArgumentError, message: be =~ /\[dtype, shape\]/)
    expect { add.bind(Array.new(300) { [:f32, [1], [1]] }, []) }.to raise_exception(ArgumentError, message: be =~ /at most 256/)
    expect { bound.call(x) }.to raise_exception(TypeError)
  end

  it "passes a bound kernel zeroed scratch memory after its outputs, fresh at every call" do
    source = "#include <stdint.h>\nvoid scratch(char **b, const int64_t *n) { double *s = (double *)b[1]; ((double *)b[0])[0] = s[0] + s[99]; s[0] = 5; s[99] = 7; }\n"
    kernel = @compiler.compile(source).kernel("scratch")
    bound = kernel.bind([], [[:f64, []]], 800)
    2.times { expect(bound.call([])[0].to_a).to be == 0.0 }
    expect { kernel.bind([], [[:f64, []]], -1) }.to raise_exception(ArgumentError, message: be =~ /negative/)
    expect { kernel.bind(Array.new(255) { [:f32, [1], [1]] }, [[:f64, []]], 8) }.to raise_exception(ArgumentError, message: be =~ /at most 256/)
  end

  it "checks the arguments it can" do
    kernel = @compiler.compile(source).kernel("one")
    expect { kernel.call([1.0], [[:f32, []]], []) }.to raise_exception(TypeError)
    expect { kernel.call([], [[:f32]], []) }.to raise_exception(ArgumentError, message: be =~ /\[dtype, shape\]/)
    expect { kernel.call([], [[:f16, [1]]], []) }.to raise_exception(ArgumentError, message: be =~ /dtype/)
    expect { kernel.call([], [[:f32, [-1]]], []) }.to raise_exception(ArgumentError)
    expect { kernel.call([], Array.new(300) { [:f32, [1]] }, []) }.to raise_exception(ArgumentError, message: be =~ /at most 256/)
    # Only Library#kernel makes kernels (TypeError on CRuby, NoMethodError on TruffleRuby).
    expect { Maurograd::CPU::Kernel.new }.to raise_exception(StandardError, message: be =~ /alloc/)
    expect { Maurograd::CPU::BoundKernel.new }.to raise_exception(StandardError, message: be =~ /alloc/)
  end
end
