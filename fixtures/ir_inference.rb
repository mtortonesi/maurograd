# Helpers for tests of the IR ops' type inference.
module IRInference
  # The result types of op `name` for operands of these types.
  def infer(name, types, **attrs)
    op = Maurograd::IR.registry.fetch(name)
    op.infer(types, op.normalize_attrs(types, attrs))
  end

  # Expects the inference to fail with exactly this message.
  def expect_rejected(message, name, types, **attrs)
    expect { infer(name, types, **attrs) }.to raise_exception(ArgumentError, message: be == message)
  end
end
