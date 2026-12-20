# Builds maurograd_cpu: the CPU backend's arrays and kernels. Needs a C
# compiler and BLAS/LAPACK: Apple's Accelerate on macOS, OpenBLAS (which
# includes LAPACK) elsewhere; MAUROGRAD_BLAS=accelerate|openblas overrides.
# Numo is not needed.
require "mkmf"

extension_name = "maurograd_cpu"

default_blas = RUBY_PLATFORM.include?("darwin") ? "accelerate" : "openblas"
blas = (ENV["MAUROGRAD_BLAS"] || default_blas).downcase
abort "MAUROGRAD_BLAS must be 'accelerate' or 'openblas', got '#{blas}'" unless %w[accelerate openblas].include?(blas)
abort "MAUROGRAD_BLAS=accelerate is only available on macOS" if blas == "accelerate" && !RUBY_PLATFORM.include?("darwin")

# Flags (keep conservative; you can add -O3 -march=native later)
$CFLAGS << " -O3 -Wall -Wno-unused-parameter"
$CFLAGS << " -std=c11"
# Floating point as written: no contraction of a * b + c into a fused
# multiply-add, which compilers do by default (clang within an expression,
# GCC across statements), so that results don't depend on the compiler,
# and generated kernels (Maurograd::Codegen), compiled the same way, give
# the same results bit for bit.
$CFLAGS << " -ffp-contract=off"

if blas == "accelerate"
  # ACCELERATE_NEW_LAPACK selects Accelerate's current CBLAS/LAPACK headers
  # (the old ones are deprecated since macOS 13.3).
  $CFLAGS << " -DMAUROGRAD_USE_ACCELERATE -DACCELERATE_NEW_LAPACK"
  $LDFLAGS << " -framework Accelerate"
  have_header("Accelerate/Accelerate.h") or abort "Accelerate framework headers not found (are the Xcode command line tools installed?)"
else
  # Find OpenBLAS include and lib paths

  # Try pkg-config first (portable across distros; how apt's libopenblas-dev
  # and most Linux package managers register themselves).
  pkg_config("openblas")

  # Prefer Homebrew OpenBLAS if present; otherwise fall back to common
  # Linux system prefixes (apt's libopenblas-dev installs under plain /usr).
  openblas_candidates = [
    ENV["OPENBLAS_DIR"],
    "/opt/homebrew/opt/openblas",   # Apple Silicon
    "/usr/local/opt/openblas",      # Intel Homebrew
    "/usr"                          # common Linux system install
  ].compact.uniq

  openblas_inc = nil
  openblas_lib = nil

  openblas_candidates.each do |prefix|
    inc = File.join(prefix, "include")
    lib = File.join(prefix, "lib")
    next unless File.directory?(inc) && File.directory?(lib)
    openblas_inc = inc
    openblas_lib = lib
    break
  end

  # Adds -I and -L only if found
  if openblas_inc && openblas_lib
    dir_config("openblas", openblas_inc, openblas_lib)
  end

  # Check headers + library
  have_header("cblas.h") or abort "cblas.h not found (install openblas and/or set OPENBLAS_DIR)"
  have_library("openblas") or abort "libopenblas not found"
end

# dlopen, for generated kernels (Maurograd::CPU::Library): in libc on
# macOS and recent glibc, in libdl on older Linux.
have_func("dlopen", "dlfcn.h") || have_library("dl", "dlopen") or abort "dlopen not found"

warn "[extconf] BLAS backend: #{blas}"

create_makefile(extension_name)
