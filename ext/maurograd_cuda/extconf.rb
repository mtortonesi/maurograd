require "mkmf"

# Optional extension: arrays on NVIDIA GPUs and kernels compiled at
# runtime, used by the CUDA backend (lib/maurograd/backends/cuda.rb). Only
# buildable where the CUDA toolkit is installed; bin/build_ext skips it
# otherwise. Needs the driver API (libcuda, which comes with the driver),
# NVRTC, the runtime compiler, and cuBLAS (CUDA 12 or later); not nvcc.

extension_name = "maurograd_cuda"

# The toolkit: CUDA_HOME or CUDA_PATH selects it explicitly.
cuda_home = [ENV["CUDA_HOME"], ENV["CUDA_PATH"], "/usr/local/cuda", "/opt/cuda"].compact.find { |dir| File.file?(File.join(dir, "include", "cuda.h")) }
abort "the CUDA toolkit was not found (install it, or set CUDA_HOME)" unless cuda_home

cuda_lib = %w[lib64 lib].map { |dir| File.join(cuda_home, dir) }.find { |dir| File.directory?(dir) }
$INCFLAGS << " -I#{cuda_home}/include"
$LDFLAGS << " -L#{cuda_lib} -Wl,-rpath,#{cuda_lib}"
$CFLAGS << " -O2 -std=c11 -Wall -Wno-unused-parameter"

have_header("cuda.h") or abort "cuda.h not found under #{cuda_home}"
have_header("nvrtc.h") or abort "nvrtc.h not found under #{cuda_home}"
have_library("cuda", "cuInit", "cuda.h") or abort "libcuda not found (is the NVIDIA driver installed?)"
have_library("nvrtc", "nvrtcVersion", "nvrtc.h") or abort "libnvrtc not found under #{cuda_lib}"
have_header("cublas_v2.h") or abort "cublas_v2.h not found under #{cuda_home}"
have_library("cublas", "cublasSgemm_v2_64") or abort "libcublas (of CUDA 12 or later) not found under #{cuda_lib}"

create_makefile(extension_name)
