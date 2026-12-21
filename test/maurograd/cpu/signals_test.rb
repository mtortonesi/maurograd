require "maurograd"
require "rbconfig"

# Profilers' timer signals arriving during a BLAS or LAPACK call: on macOS,
# Accelerate's multithreaded routines interrupted by one could spin
# forever, so the CPU backend blocks them for the call. A child process
# runs matrix products, a convolution and the LAPACK routines under
# StackProf's wall-clock and CPU-time timers, sampling every 100 us; it
# must finish, and StackProf must still take samples.
module CPUSignalsCheck
  SCRIPT = <<~RUBY
    begin
      require "stackprof"
    rescue LoadError
      exit 3
    end
    require "maurograd"
    c = Maurograd::CPU
    rng = Random.new(1)
    m = ->(*shape) { c.reshape(c.array(Array.new(shape.reduce(:*)) { rng.rand(-1.0..1.0) }, :f32), shape) }
    a = m.call(256, 256)
    x = m.call(4, 8, 32, 32)
    w = m.call(16, 8, 3, 3)
    b = m.call(256, 4)
    %i[wall cpu].each do |mode|
      profile = StackProf.run(mode: mode, interval: 100) do
        300.times do
          c.matmul(a, a, false, false)
          c.conv2d(x, w, 1, 1)
          c.solve(a, b)
          c.inv(a)
        end
      end
      puts "\#{mode} samples \#{profile[:samples]}"
    end
  RUBY
  TIMEOUT = 120
end

describe "Maurograd::CPU under a profiler's timer signals" do
  it "finishes BLAS and LAPACK calls, and the profiler still samples" do
    skip "StackProf runs on CRuby only" unless RUBY_ENGINE == "ruby"

    out_r, out_w = IO.pipe
    pid = Process.spawn(RbConfig.ruby, "-e", CPUSignalsCheck::SCRIPT, out: out_w, err: File::NULL)
    out_w.close
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + CPUSignalsCheck::TIMEOUT
    until (status = Process.wait2(pid, Process::WNOHANG)&.last)
      if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
        Process.kill(:KILL, pid)
        Process.wait(pid)
        break
      end
      sleep 0.05
    end
    output = out_r.read
    out_r.close
    skip "StackProf is not installed" if status&.exitstatus == 3

    expect(status).not.to be_nil # hung: killed after TIMEOUT seconds
    expect(status.success?).to be == true
    %w[wall cpu].each { |mode| expect(output[/#{mode} samples (\d+)/, 1].to_i).to be > 0 }
  end
end
