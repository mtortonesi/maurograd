require "digest"
require "fileutils"
require "tempfile"

module Maurograd
  module CUDA
    # Compiles CUDA C++ for the GPU, with NVRTC, and loads it, caching the
    # machine code on disk next to the CPU backend's compiled kernels
    # (Codegen::CCompiler): later processes load it without compiling.
    #
    # The cache file is named by a SHA-256 digest of the source, the
    # options (the GPU's architecture among them), NVRTC's version and
    # Maurograd's, and written in one step, so that processes compiling the
    # same source at once never see a partial file.
    class Compiler
      # Options for every kernel: floating point as written, as on the CPU
      # (no contraction into fused multiply-adds, denormals kept, division
      # and square root correctly rounded).
      OPTIONS = %w[-std=c++17 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true].freeze

      # How many sources compile at once.
      THREADS = 8

      # The compiler the backend uses.
      #
      # @return [Compiler]
      def self.default = @default ||= new

      # @return [String] where compiled kernels are cached
      attr_reader :cache_dir

      # @return [Integer] how many sources this compiler has compiled, not
      #   found in the cache
      attr_reader :compiled

      # @param cache_dir [String]
      def initialize(cache_dir: Codegen::CCompiler.default_cache_dir)
        @cache_dir = File.expand_path(cache_dir)
        @libraries = {}
        @compiled = 0
      end

      # Compiles the source (or loads it from the cache) and loads it on
      # the GPU. The same source gives the same Library while this compiler
      # lives.
      #
      # @param source [String]
      # @return [Library]
      # @raise [CompileError] if the source doesn't compile
      def compile(source)
        @libraries[source] ||= CUDA.load(cubin(source))
      end

      # Compiles several sources (see #compile), those not in the cache at
      # the same time.
      #
      # @param sources [Array<String>]
      # @return [Array<Library>]
      # @raise [CompileError] if one doesn't compile
      def compile_all(sources)
        missing = sources.uniq.reject { |s| @libraries.key?(s) || File.exist?(path_for(s)) }
        if missing.size > 1
          queue = Queue.new(missing).close
          threads = ::Array.new([missing.size, THREADS].min) do
            Thread.new do
              while (source = queue.pop) do cubin(source) end
            end.tap { |t| t.report_on_exception = false }
          end
          threads.each(&:join)
        end
        sources.map { |s| compile(s) }
      end

      # @return [Array<String>] the options, for the GPU at hand
      def options = @options ||= [*OPTIONS, "--gpu-architecture=sm_#{architecture}"].freeze

      # The architecture to compile for: the GPU's compute capability, or,
      # where NVRTC is older than the GPU, the newest it knows with the
      # same major version, whose machine code the GPU runs too.
      #
      # @return [Integer] e.g. 120, for 12.0
      # @raise [CompileError] if NVRTC can't compile for the GPU
      def architecture
        major, minor = CUDA.device_info[:compute_capability]
        CUDA.compiler_architectures.select { |a| a / 10 == major && a % 10 <= minor }.max or
          raise CompileError, "NVRTC #{CUDA.compiler_version.join(".")} can't compile for this GPU (compute capability #{major}.#{minor})"
      end

      # Where the machine code of a source is cached.
      #
      # @param source [String]
      # @return [String]
      def path_for(source)
        key = Digest::SHA256.hexdigest([VERSION, CUDA.compiler_version.join("."), options.join(" "), source].join("\0"))[0, 32]
        File.join(cache_dir, "#{key}.cubin")
      end

      private

      def cubin(source)
        path = path_for(source)
        return File.binread(path) if File.exist?(path)

        code = CUDA.compile_source(source, options)
        @compiled += 1
        FileUtils.mkdir_p(cache_dir)
        Tempfile.create("build-", cache_dir, binmode: true) do |f|
          f.write(code)
          f.close
          File.rename(f.path, path)
        end
        code
      end
    end
  end
end
