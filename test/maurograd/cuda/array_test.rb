require "maurograd"
require "cuda_tests"

# The CUDA backend's arrays and memory (the maurograd_cuda extension).
describe "Maurograd::CUDA arrays" do
  include CUDATests

  def lib = Maurograd::CUDA

  def host(values, dtype = :f32) = Maurograd::CPU.array(values, dtype)

  def gpu(values, dtype = :f32) = cuda.from(host(values, dtype))

  it "copies host arrays to the GPU and back, in every dtype and shape" do
    [[:f32, 1.5], [:f64, 0.1], [:i32, -7]].each do |dtype, value|
      [[], [0], [3], [2, 0, 3], [2, 3, 4], [1] * 8].each do |shape|
        x = Maurograd::CPU.full(shape, value, dtype)
        y = cuda.from(x)
        expect([y.class, y.dtype, y.shape, y.size, y.ndim]).to be == [lib::Array, dtype, shape, x.size, shape.size]
        expect(y.to_host).to be == x
      end
    end
    expect(cuda.from(host([[1, 2], [3, 4]]).then { |x| Maurograd::CPU.transpose(x, [1, 0]) }).to_a).to be == [[1.0, 3.0], [2.0, 4.0]]
  end

  it "fills arrays, with values whose two halves differ too" do
    [[:f32, 0.1], [:f64, 0.1], [:f64, 0.0], [:f64, -Float::INFINITY], [:i32, -2**31]].each do |dtype, value|
      [[], [5], [3, 1000]].each { |shape| expect(lib.full(shape, value, dtype).to_host).to be == Maurograd::CPU.full(shape, value, dtype) }
    end
    expect { lib.full([1], 0.5, :i32) }.to raise_exception(ArgumentError, message: be =~ /not an i32 value/)
    expect { lib.full([1], 1, :f16) }.to raise_exception(ArgumentError, message: be =~ /unknown dtype/)
    expect { lib.full([1] * 9, 1, :f32) }.to raise_exception(ArgumentError, message: be =~ /at most 8 dimensions/)
  end

  it "makes views as the CPU does, sharing storage" do
    values = (0...24).each_slice(4).each_slice(3).to_a
    views = {
      transpose: ->(l, x) { l.transpose(x, [2, 0, 1]) },
      slice: ->(l, x) { l.slice(x, 1, 1, 3) },
      of_views: ->(l, x) { l.slice(l.transpose(l.slice(x, 2, 1, 4), [1, 2, 0]), 0, 2, 3) },
      empty: ->(l, x) { l.slice(x, 0, 1, 1) },
      broadcast: ->(l, x) { l.broadcast_to(l.slice(x, 1, 1, 2), [5, 2, 3, 4]) },
      reshape: ->(l, x) { l.reshape(l.slice(x, 0, 1, 2), [4, 3]) }
    }
    GC.disable # it would free other tests' arrays (TruffleRuby's still can)
    views.each_value do |view|
      want = view.call(Maurograd::CPU, host(values))
      x = gpu(values)
      live = lib.memory[:live]
      got = view.call(lib, x)
      expect(lib.memory[:live]).to be <= live
      expect([got.shape, got.strides, got.contiguous?]).to be == [want.shape, want.strides, want.contiguous?]
      expect(got.to_a).to be == want.to_a
    end
  ensure
    GC.enable
  end

  it "rejects views that don't fit" do
    x = gpu([[1, 2, 3], [4, 5, 6]])
    expect { lib.reshape(x, [4]) }.to raise_exception(ArgumentError)
    expect { lib.reshape(lib.transpose(x, [1, 0]), [6]) }.to raise_exception(ArgumentError, message: be =~ /contiguous/)
    expect { lib.transpose(x, [0, 0]) }.to raise_exception(ArgumentError)
    expect { lib.broadcast_to(x, [3, 3]) }.to raise_exception(ArgumentError)
    expect { lib.slice(x, 1, 2, 4) }.to raise_exception(ArgumentError)
    expect { lib.slice(x, 2, 0, 1) }.to raise_exception(ArgumentError)
    expect { lib.reshape(host([1]), [1]) }.to raise_exception(TypeError)
    expect { lib.from_binary("123", :f32, [1]) }.to raise_exception(ArgumentError)
  end

  it "compares, reads and describes arrays" do
    x = gpu([[1, 2], [3, 4]])
    expect(x == gpu([[1, 2], [3, 4]])).to be == true
    expect(x == gpu([[1, 2], [3, 5]])).to be == false
    expect(x == gpu([1, 2, 3, 4])).to be == false
    expect(x == gpu([[1, 2], [3, 4]], :f64)).to be == false
    expect(gpu([7], :i32).item).to be == 7
    expect { x.item }.to raise_exception(ArgumentError)
    expect(x.inspect).to be == "#<Maurograd::CUDA::Array f32[2,2] [[1.0, 2.0], [3.0, 4.0]]>"
    expect(x.dup).to be_equal(x)
  end

  it "reuses freed memory, so that a loop's garbage doesn't grow" do
    # What the pool hands out before it collects (memory.c).
    allowance = [256 << 20, lib.device_info[:memory] / 16].max
    steps = 3 * allowance / (16 << 20)
    x = lib.full([4 << 20], 1, :f32) # 16 MB
    GC.start
    lib.release_memory
    before = lib.memory
    steps.times { x += 1.0 }
    after = lib.memory
    # (On TruffleRuby the JVM also collects by itself, and garbage is freed
    # by another thread, which can lag behind on a busy machine.)
    cruby = RUBY_ENGINE == "ruby"
    expect(after[:collections]).to be >= before[:collections] + 2 if cruby
    expect(after[:live] + after[:cached] - before[:live]).to be < allowance * (cruby ? 1.5 : 2.5)
    expect([x.to_host[0], x.to_host[-1]]).to be == [steps + 1.0, steps + 1.0]

    x = nil
    GC.start
    # (TruffleRuby frees the garbage a little after GC.start.)
    100.times do
      lib.release_memory
      after = lib.memory # (Once: they may be freed between two readings.)
      break if after[:cached] == 0 && after[:live] <= before[:live]

      sleep(0.01)
    end
    expect(after[:cached]).to be == 0
  end

  it "collects a loop's garbage with minor collections, and old garbage with a full one" do
    skip("no minor collections here") unless RUBY_ENGINE == "ruby"

    allowance = [256 << 20, lib.device_info[:memory] / 16].max
    size = 4 << 20 # 16 MB
    quarter = allowance / (4 * 4 * size) # in arrays
    GC.start
    lib.release_memory
    x = lib.full([size], 1, :f32)
    (8 * quarter).times { x += 1.0 }

    before = lib.memory[:collections]
    majors = GC.stat(:major_gc_count)
    (16 * quarter).times { x += 1.0 }
    expect(lib.memory[:collections] - before).to be >= 2
    # (Ruby may run one of its own.)
    expect(GC.stat(:major_gc_count) - majors).to be <= 1

    # Three quarters of the allowance, grown old, then dropped: minor
    # collections don't free them.
    old = Array.new(3 * quarter) { lib.full([size], 0, :f32) }
    4.times { GC.start }
    live = lib.memory[:live]
    expect(live).to be >= 3 * quarter * 4 * size
    majors = GC.stat(:major_gc_count)
    old.clear
    (8 * quarter).times { x += 1.0 }
    expect(GC.stat(:major_gc_count)).to be > majors
    (8 * quarter).times { x += 1.0 }
    expect(lib.memory[:live] + lib.memory[:cached]).to be < allowance * 1.5
  end

  it "raises NoMemoryError for more than the GPU has, and goes on" do
    expect { lib.full([1 << 40], 0, :f32) }.to raise_exception(NoMemoryError)
    expect((gpu([1, 2]) + 1).to_a).to be == [2.0, 3.0]
  end

  it "works from several threads" do
    sums = 8.times.map { |i| Thread.new { 20.times.sum { cuda.sum(gpu([i, 1]) * 2.0).item } } }.map(&:value)
    expect(sums).to be == 8.times.map { |i| 20 * 2.0 * (i + 1) }
  end

  it "refuses to run in a forked process, clearly" do
    skip("no fork here") unless Process.respond_to?(:fork) # TruffleRuby

    x = gpu([1])
    reader, writer = IO.pipe
    pid = fork do
      reader.close
      message = begin
        (x + 1).to_a.inspect
      rescue lib::Error => e
        e.message
      end
      writer.write(message)
      writer.close
      exit!(0)
    end
    writer.close
    expect(reader.read).to be =~ /forked process/
    Process.wait(pid)
  end
end
