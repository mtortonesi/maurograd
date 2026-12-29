require "digest"
require "fileutils"
require "open3"
require "rbconfig"
require "shellwords"
require "tmpdir"

module Maurograd
  # Generated code: kernels written as C source, compiled at runtime and
  # loaded into the CPU backend.
  module Codegen
    # Raised when C source can't be compiled, or there is no C compiler.
    class CompileError < StandardError; end

    # Compiles C source into a shared library and loads it
    # (Maurograd::CPU::Library), caching the library on disk: the same
    # source, compiler and flags give the same file, so later processes
    # load it without compiling.
    #
    # The cache file is named by a SHA-256 digest of the source, the
    # compiler (its command and the first line of its --version), the
    # flags, Maurograd's version and the platform. A library is built in a
    # temporary directory inside the cache and renamed into place, so that
    # processes compiling the same source at once never see a partial file.
    # Next to each library is its source (the same name, .c), for reading.
    #
    # @example
    #   library = Maurograd::Codegen::CCompiler.default.compile(source)
    #   library.kernel("mg_k0").call([x], [[:f32, [3]]], [3])
    class CCompiler
      # Flags for every kernel: optimized, position independent, and
      # computing floating point exactly as written (no contraction into
      # fused multiply-adds, no fast math), as the extension's kernels do.
      # sin and cos stay calls of their own: compilers merge a sin and a cos
      # of one value into one sincos call (clang into macOS's
      # __sincosf_stret), whose results can differ in the last bit from
      # the extension's sinf and cosf. The other libm functions stay calls
      # too: where an operand is a constant, on one side of a branch even,
      # GCC computes the result itself, correctly rounded, which libm's
      # (the extension's) need not be. (sqrt is, always.)
      #
      # -O3, as for the extension: at -O2 GCC vectorizes only the loops whose
      # length it knows to fit (before GCC 12, none), and a kernel's isn't
      # known until it runs. That made compiled steps slower than eager ones.
      FLAGS = (%w[-O3 -std=c11 -fPIC -shared -ffp-contract=off -fno-fast-math -w] +
        %w[sin cos exp log log1p tanh pow].flat_map { |f| ["-fno-builtin-#{f}", "-fno-builtin-#{f}f"] }).freeze

      # The compiler Maurograd uses unless told otherwise.
      #
      # @return [CCompiler]
      def self.default = @default ||= new

      # @return [Array<String>] the compiler's command
      attr_reader :command

      # @return [Array<String>] the compiler's flags
      attr_reader :flags

      # @return [Array<String>] what to link with (after the source)
      attr_reader :libs

      # @return [String] where compiled libraries are cached
      attr_reader :cache_dir

      # @param command [Array<String>, String] the C compiler (default: the
      #   environment's MAUROGRAD_CC, else the compiler Ruby was built with)
      # @param flags [Array<String>]
      # @param libs [Array<String>] (default: Accelerate on macOS, for its
      #   vector math; libm elsewhere)
      # @param cache_dir [String] (default: MAUROGRAD_CACHE_DIR, else
      #   $XDG_CACHE_HOME/maurograd/kernels, else
      #   ~/.cache/maurograd/kernels)
      def initialize(command: self.class.default_command, flags: FLAGS, libs: self.class.default_libs, cache_dir: self.class.default_cache_dir)
        @command = command.is_a?(String) ? Shellwords.split(command) : command.dup.freeze
        @flags = flags.dup.freeze
        @libs = libs.dup.freeze
        @cache_dir = File.expand_path(cache_dir)
        @libraries = {}
        @mutex = Mutex.new
      end

      # Compiles the source (or loads it from the cache) and opens it. The
      # same source gives the same Library while this compiler lives.
      #
      # @param source [String] C source
      # @return [Maurograd::CPU::Library]
      # @raise [CompileError] if the source doesn't compile, or there is no
      #   compiler (and the cache doesn't have the library)
      def compile(source)
        key = key(source)
        @mutex.synchronize { @libraries[key] ||= load(key, source) }
      end

      # Where the library compiled from the source is cached.
      #
      # @param source [String]
      # @return [String]
      def path_for(source) = File.join(cache_dir, "#{key(source)}.#{RbConfig::CONFIG.fetch("DLEXT")}")

      # Whether the compiler runs.
      #
      # @return [Boolean]
      def available? = !identity.nil?

      # The first line the compiler prints for --version, or nil if it
      # doesn't run.
      #
      # @return [String, nil]
      def identity
        return @identity if defined?(@identity)

        @identity = begin
          output, status = Open3.capture2e(*command, "--version")
          status.success? ? output.lines.first.to_s.strip : nil
        rescue SystemCallError
          nil
        end
      end

      # @return [String]
      def inspect = "#<#{self.class.name} #{command.join(" ")} #{flags.join(" ")}, cache #{cache_dir}>"

      class << self
        # @return [Array<String>]
        def default_command = Shellwords.split(ENV.fetch("MAUROGRAD_CC") { RbConfig::CONFIG.fetch("CC") })

        # @return [Array<String>]
        def default_libs = RUBY_PLATFORM.include?("darwin") ? %w[-framework Accelerate] : %w[-lm]

        # @return [String]
        def default_cache_dir
          ENV.fetch("MAUROGRAD_CACHE_DIR") do
            base = ENV.fetch("XDG_CACHE_HOME") { File.join(Dir.home, ".cache") }
            File.join(base, "maurograd", "kernels")
          rescue ArgumentError # no home directory
            File.join(Dir.tmpdir, "maurograd-kernels")
          end
        end
      end

      private

      def key(source)
        Digest::SHA256.hexdigest([VERSION, RUBY_PLATFORM, command.join(" "), identity.to_s, flags.join(" "), libs.join(" "), source].join("\0"))[0, 32]
      end

      def load(key, source)
        path = File.join(cache_dir, "#{key}.#{RbConfig::CONFIG.fetch("DLEXT")}")
        build(path, source) unless File.exist?(path)
        Maurograd::CPU::Library.open(path)
      end

      def build(path, source)
        raise CompileError, "no C compiler to compile kernels with (#{command.join(" ")}): set MAUROGRAD_CC" unless available?

        FileUtils.mkdir_p(cache_dir)
        Dir.mktmpdir("build-", cache_dir) do |dir|
          c = File.join(dir, "kernels.c")
          library = File.join(dir, File.basename(path))
          File.write(c, source)
          output, status = Open3.capture2e(*command, *flags, "-o", library, c, *libs)
          raise CompileError, "compiling kernels failed (#{command.join(" ")}):\n#{output}" unless status.success?

          File.rename(c, path.sub(/\.[^.]+\z/, ".c"))
          File.rename(library, path)
        end
      end
    end
  end
end
