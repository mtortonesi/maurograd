# Smoke test for the *installed* gems, run by CI after building and
# installing them (and runnable by hand): loads Maurograd outside the repo,
# checks it really came from an installed gem and needs no Numo, trains a
# few steps, and solves a linear system (through LAPACK on the CPU).
#
#   ruby script/smoke_installed_gem.rb        # maurograd, CPU backend
#   ruby script/smoke_installed_gem.rb ruby   # maurograd, Ruby backend
#   ruby script/smoke_installed_gem.rb mlx    # maurograd-mlx, MLX backend
#   ruby script/smoke_installed_gem.rb cuda   # maurograd-cuda, CUDA backend
#
# Kept out of test/: sus loads every .rb file there.
backend = (ARGV[0] || "cpu").to_sym

require "maurograd"

loaded_from = $LOADED_FEATURES.find { |f| f.end_with?("/maurograd.rb") }
unless loaded_from&.include?("/gems/maurograd-")
  abort "maurograd was loaded from #{loaded_from.inspect}, not from an installed gem"
end
abort "loading maurograd loaded Numo" if defined?(Numo)

Maurograd.backend = backend
Maurograd.seed!(1)

model = Maurograd::Layers::Sequential.new(
  Maurograd::Layers::Conv2D.new(1, 2, 3), Maurograd::Layers::BatchNorm2D.new(2),
  Maurograd::Layers::ReLU.new, Maurograd::Layers::MaxPool2D.new(2),
  Maurograd::Layers::Flatten.new, Maurograd::Layers::Linear.new(2 * 3 * 3, 3)
)
optimizer = Maurograd::Optim::Adam.new(model.parameters, lr: 1e-2)
x = Maurograd.rand(4, 1, 8, 8)
y = Maurograd::Tensor.new(Maurograd::CPU.array([0, 1, 2, 0], :i32))

losses = Array.new(5) do
  optimizer.zero_grad
  loss = Maurograd::Losses::CrossEntropyWithLogits.apply(model.forward(x), y)
  loss.backward
  optimizer.step
  loss.item
end

abort "loss did not decrease: #{losses.inspect}" unless losses.last < losses.first

# Through LAPACK on the CPU: an install that links a BLAS without LAPACK
# could load fine and die here, at the first call.
a = Maurograd::Tensor.new([[2.0, 1.0], [1.0, 3.0]], requires_grad: true)
solution = Maurograd.solve(a, Maurograd::Tensor.new([[3.0], [4.0]])).to_host.to_a.flatten
abort "solve gave #{solution.inspect}, not [1, 1]" unless solution.all? { |v| (v - 1).abs < 1e-5 }
abort "logdet gave #{a.logdet.item}, not log 5" unless (a.logdet.item - Math.log(5)).abs < 1e-5

puts "maurograd #{Maurograd::VERSION} (#{loaded_from}) on #{backend}: " \
  "loss #{losses.first.round(4)} -> #{losses.last.round(4)}"
