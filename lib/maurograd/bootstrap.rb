module Maurograd
  # Process-level setup that has to happen before the native libraries load.
  module Bootstrap
    # Environment variables that cap the thread pools of the BLAS/OpenMP
    # libraries we load.
    BLAS_THREAD_VARS = %w[OPENBLAS_NUM_THREADS OMP_NUM_THREADS].freeze

    # Defaults BLAS/OpenMP thread pools to a single thread, unless the user
    # has already chosen a value.
    #
    # Why: OpenBLAS's worker threads busy-wait between calls and compete
    # with everything else for the cores, and at the matrix sizes
    # Maurograd works with multithreaded BLAS has little to gain. On a
    # 10-core Apple M5 with two OpenBLAS pools loaded (Numo's and the C
    # extension's, before 0.4), one LeNet training step went from 13 ms
    # (single-threaded) to 278 ms (default threading). The maurograd_cpu
    # extension links OpenBLAS on Linux; programs that also load Numo get
    # numo-linalg's.
    #
    # This must run before those libraries are loaded: they read the
    # variables once, when they initialize. To experiment with threading,
    # set the variables explicitly in the environment of the process.
    #
    # @return [void]
    def self.limit_blas_threads!
      BLAS_THREAD_VARS.each { |var| ENV[var] ||= "1" }
    end
  end
end
