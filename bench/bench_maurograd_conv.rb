#!/usr/bin/env ruby
# bench/bench_maurograd_conv.rb
require_relative "threads"
require_relative "../lib/maurograd"

include Maurograd

# The other two scripts time the CPU, so this one does whatever
# MAUROGRAD_BACKEND says.
Maurograd.backend = :cpu
Maurograd.seed!(0)

def now
  Process.clock_gettime(Process::CLOCK_MONOTONIC)
end

# Params "fair"
n = Integer(ENV.fetch("N", "32"))
cin = Integer(ENV.fetch("CIN", "1"))
h = Integer(ENV.fetch("H", "28"))
w = Integer(ENV.fetch("W", "28"))
cout = Integer(ENV.fetch("COUT", "8"))
kh = Integer(ENV.fetch("KH", "3"))
kw = Integer(ENV.fetch("KW", "3"))
stride = Integer(ENV.fetch("STRIDE", "1"))
padding = Integer(ENV.fetch("PAD", "1"))

iters = Integer(ENV.fetch("ITERS", "20"))
warmup = Integer(ENV.fetch("WARMUP", "5"))

x = Maurograd.randn(n, cin, h, w, requires_grad: true)
wgt = Maurograd.randn(cout, cin, kh, kw, requires_grad: true)
bias = Maurograd.randn(cout, requires_grad: true)
leaves = [x, wgt, bias]

# Warmup
warmup.times do
  leaves.each(&:zero_grad)
  x.conv2d(wgt, bias, stride: stride, padding: padding).sum.backward
end

t_fwd = 0.0
t_bwd = 0.0

iters.times do
  leaves.each(&:zero_grad)

  t0 = now
  y = x.conv2d(wgt, bias, stride: stride, padding: padding)
  t1 = now

  y.sum.backward
  t2 = now

  t_fwd += (t1 - t0)
  t_bwd += (t2 - t1)
end

puts({
  impl: "maurograd_cpu", threads: BENCH_THREADS,
  n: n, cin: cin, cout: cout, h: h, w: w, kh: kh, kw: kw, stride: stride, pad: padding,
  iters: iters,
  fwd_ms_avg: (t_fwd / iters) * 1000.0,
  bwd_ms_avg: (t_bwd / iters) * 1000.0,
  total_ms_avg: ((t_fwd + t_bwd) / iters) * 1000.0
}.inspect)
