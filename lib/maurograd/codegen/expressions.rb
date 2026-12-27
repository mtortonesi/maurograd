module Maurograd
  module Codegen
    # The elementwise ops as C expressions, for the emitters that write
    # kernels (Kernel) in C (CEmitter) and in CUDA C++ (CUDA::Emitter): one
    # definition of what each op computes, NaNs and out-of-range casts
    # included. The emitters declare mg_f32 and mg_f64, which make floats
    # of their bits.
    module Expressions
      # C types, by dtype.
      CTYPES = {f32: "float", f64: "double", i32: "int32_t"}.freeze

      # A number as a C expression, rounded to the dtype as the backends
      # round a constant.
      #
      # @param value [Numeric]
      # @param dtype [Symbol]
      # @return [String]
      def literal(value, dtype)
        case dtype
        when :f32 then format("mg_f32(0x%08xu)", [value.to_f].pack("e").unpack1("L<"))
        when :f64 then format("mg_f64(0x%016xull)", [value.to_f].pack("E").unpack1("Q<"))
        else (value == -2**31) ? "INT32_MIN" : "((int32_t)#{value})"
        end
      end

      # The CPU backend's expression for an op (elementwise.c). pow's
      # exponent, unless it is 2, is a variable the emitter declares:
      # pe<id>.
      #
      # @param v [Kernel::Value] an elementwise op's value
      # @param args [Array<String>] its operands, as C expressions
      # @return [String]
      def expression(v, args)
        a, b = args
        dtype = v.operands.first.dtype
        int = dtype == :i32
        f32 = dtype == :f32
        one = f32 ? "1.0f" : "1.0"
        zero = f32 ? "0.0f" : "0.0"
        libm = ->(name) { f32 ? "#{name}f" : name }
        case v.op
        when :neg then int ? "(int32_t)(0u - (uint32_t)#{a})" : "-#{a}"
        when :abs then int ? "(#{a} < 0 ? (int32_t)(0u - (uint32_t)#{a}) : #{a})" : "#{libm.call("fabs")}(#{a})"
        when :exp, :log, :log1p, :sqrt, :tanh, :sin, :cos then "#{libm.call(v.op.to_s)}(#{a})"
        when :logistic then "#{one} / (#{one} + #{libm.call("exp")}(-#{a}))"
        when :relu then "(#{a} > #{zero} ? #{a} : #{zero})"
        when :pow
          e = f32 ? [v.attrs[:exponent].to_f].pack("e").unpack1("e") : v.attrs[:exponent].to_f
          (e.to_r == 2) ? "(#{a} * #{a})" : "#{libm.call("pow")}(#{a}, pe#{v.id})"
        when :add, :sub, :mul
          sign = {add: "+", sub: "-", mul: "*"}[v.op]
          int ? "(int32_t)((uint32_t)#{a} #{sign} (uint32_t)#{b})" : "(#{a} #{sign} #{b})"
        when :div then "(#{a} / #{b})"
        when :maximum then int ? "(#{a} > #{b} ? #{a} : #{b})" : "((#{a} > #{b} || #{a} != #{a}) ? #{a} : #{b})"
        when :minimum then int ? "(#{a} < #{b} ? #{a} : #{b})" : "((#{a} < #{b} || #{a} != #{a}) ? #{a} : #{b})"
        when :relu_grad then "(#{b} > #{zero} ? #{a} : #{zero})"
        when :tanh_grad then "(#{a} * (#{one} - #{b} * #{b}))"
        when :logistic_grad then "(#{a} * (#{b} * (#{one} - #{b})))"
        when :greater then "(#{CTYPES[dtype]})(#{a} > #{b})"
        when :greater_equal then "(#{CTYPES[dtype]})(#{a} >= #{b})"
        when :cast then cast(a, dtype, v.dtype)
        else raise ArgumentError, "no C for #{v.op}"
        end
      end

      # As the backend's cast loops: floats to i32 truncate, out of range
      # and NaN give INT32_MIN.
      #
      # @param a [String] a C expression
      # @param from [Symbol] its dtype
      # @param to [Symbol]
      # @return [String]
      def cast(a, from, to)
        return a if from == to
        return "(#{CTYPES[to]})#{a}" unless to == :i32

        "((double)#{a} >= -2147483648.0 && (double)#{a} < 2147483648.0 ? (int32_t)(double)#{a} : INT32_MIN)"
      end
    end
  end
end
