# Test helpers for checking Maurograd against Numo, which the tests (and
# only the tests) use as a reference: conversions between Numo arrays and
# Maurograd's host arrays (Maurograd::CPU::Array).
module NumoInterop
  extend self

  # The IR dtype of a Numo array: :f32 (SFloat), :f64 (DFloat) or :i32
  # (integer classes).
  def numo_dtype(a) = Maurograd::CPU.from_numo(a).dtype

  # A Numo copy of x: a Numo array (as it is), a CPU or MLX array, a
  # Tensor (its data), or a number.
  def numo(x)
    case x
    when Numo::NArray, Numeric then x
    when Maurograd::Tensor then x.to_numo
    else x.to_numo
    end
  end

  # A CPU array of x's values (Numo arrays keep their dtype; Ruby data
  # becomes :f32).
  def cpu(x) = Maurograd::CPU.host(x)

  # Runs an IR function through the interpreter on the CPU, with Numo
  # arrays in and out.
  def run_cpu(function, arrays)
    Maurograd::IR::Interpreter.run(function, arrays.map { |a| cpu(a) }, backend: :cpu).map { |a| numo(a) }
  end

  # Casts a tensor's values, or a layer's parameters and buffers, to
  # float64 (for finite-difference checks, which float32 rounding spoils),
  # on the backend they are on.
  def float64!(obj)
    to64 = ->(a) { Maurograd::Backends.loaded.find { |b| b.native?(a) }.ir_kernels.cast(a, :f64) }
    if obj.is_a?(Maurograd::Tensor)
      obj.data = to64.call(obj.data)
    else
      obj.parameters.each { |t| t.data = to64.call(t.data) }
      obj.modules.each do |m|
        m.class.buffer_names.each do |name|
          value = m.instance_variable_get("@#{name}")
          m.instance_variable_set("@#{name}", to64.call(value)) if value
        end
      end
    end
    obj
  end

  # Sets one element of a tensor's values (CPU arrays are never changed
  # in place, so the tensor gets a new array): for finite differences.
  def set_element(tensor, index, value)
    values = tensor.to_numo
    values[*index] = value
    tensor.data = tensor.backend.from(values)
  end
end

# In tests, and in describe and with blocks.
Sus::Base.include(NumoInterop)
Sus::Context.include(NumoInterop)

# In the tests, Maurograd.seed! seeds Numo's generator too, so that inputs
# drawn from Numo after it are reproducible (Maurograd itself no longer
# uses Numo).
module NumoInterop
  module SeedNumo
    def seed!(n)
      Numo::NArray.srand(n)
      super
    end
  end
end
Maurograd.singleton_class.prepend(NumoInterop::SeedNumo)
