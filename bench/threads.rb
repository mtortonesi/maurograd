# Sets the number of CPU threads the convolution benchmarks run with, from
# THREADS (default 1; "default" leaves each library its own choice). To be
# required before the library to time: BLAS and OpenMP read these variables
# once, when they load. An environment variable, because torch-rb has no
# Torch.set_num_threads.
#
# VECLIB_MAXIMUM_THREADS is Accelerate's, on macOS.
BENCH_THREADS = ENV.fetch("THREADS", "1")

%w[OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS].each do |var|
  if BENCH_THREADS == "default"
    ENV.delete(var)
  else
    ENV[var] = Integer(BENCH_THREADS).to_s
  end
end
