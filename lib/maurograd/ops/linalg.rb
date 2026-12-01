module Maurograd
  module Ops
    # Linear algebra on square matrices: solving a linear system and the log
    # of a determinant, the two things a Gaussian's log-density needs once
    # its covariance is a full matrix C:
    #
    #   log N(x | m, C) = -1/2 (D log(2 pi) + log |det C| + (x - m)^T C^-1 (x - m))
    #
    # (and log |det J| is the change of variables in a normalizing flow).
    # Both work on 2D matrices; neither batches over leading axes yet. The
    # matrix must be invertible: the backends' LAPACK routines only warn
    # about a singular one.

    # x = A^-1 b, the solution of A x = b, for A [n, n] and b [n] or [n, k].
    # Computed by an LU factorization, without forming A^-1, which is both
    # cheaper and more accurate.
    #
    # Backward, with g the gradient of x:
    #   d/db = A^-T g               (another solve, with the transpose)
    #   d/dA = -(A^-T g) x^T        (an outer product, for each column of b)
    class Solve
      # x with a x = b (Maurograd.solve, Tensor#solve).
      #
      # @param a [Tensor] [n, n], invertible
      # @param b [Tensor] [n] or [n, k]
      # @return [Tensor] x, of b's shape
      # @raise [ArgumentError] if a isn't square or b's shape doesn't match it
      def self.apply(a, b)
        new(a, b).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(a, b)
        n = a.shape[0]
        unless a.ndim == 2 && a.shape[1] == n
          raise ArgumentError, "solve needs a square matrix, got shape #{a.shape.inspect}"
        end
        unless [1, 2].include?(b.ndim) && b.shape[0] == n
          raise ArgumentError, "solve needs b of shape [#{n}] or [#{n}, k], got #{b.shape.inspect}"
        end

        @inputs = [a, b]
      end

      # (see Maurograd::Ops::Add#forward)
      def forward
        a, b = @inputs
        bk = @backend = Ops.backend_of(a, b)
        @x = bk.solve(a.data, b.data)

        requires_grad = Ops.requires_grad?(a, b)
        out = Tensor.new(@x, requires_grad: requires_grad, backend: bk)
        out.creator = self if requires_grad
        out
      end

      # (see Maurograd::Ops::Add#backward)
      def backward(grad_output)
        a, b = @inputs
        bk = @backend
        g = grad_output.is_a?(Tensor) ? grad_output.data : grad_output

        grad_b = bk.solve(bk.transpose(a.data, 1, 0), g)
        b.accumulate_grad(grad_b) if b.requires_grad
        return unless a.requires_grad

        n = a.shape[0]
        vector = b.ndim == 1
        gb = vector ? bk.reshape(grad_b, n, 1) : grad_b
        x = vector ? bk.reshape(@x, n, 1) : @x
        a.accumulate_grad(-bk.matmul(gb, bk.transpose(x, 1, 0)))
      end
    end

    # log |det A| for a square matrix A, a scalar: -Infinity when A is
    # singular. The absolute value is what likelihoods need; for the
    # covariance matrices of Gaussians, which are positive definite, it is
    # simply log det A.
    #
    # Backward (Jacobi's formula): d log|det A| / dA = A^-T.
    class LogDet
      # log |det a| (Tensor#logdet).
      #
      # @param a [Tensor] [n, n]
      # @return [Tensor] a scalar, -Infinity for a singular matrix
      # @raise [ArgumentError] if a isn't square
      def self.apply(a)
        new(a).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(a)
        unless a.ndim == 2 && a.shape[0] == a.shape[1]
          raise ArgumentError, "logdet needs a square matrix, got shape #{a.shape.inspect}"
        end

        @inputs = [a]
      end

      # (see Maurograd::Ops::Add#forward)
      def forward
        a = @inputs.first
        bk = @backend = a.backend
        requires_grad = Ops.requires_grad?(a)
        out = Tensor.new(bk.logdet(a.data), requires_grad: requires_grad, backend: bk)
        out.creator = self if requires_grad
        out
      end

      # (see Maurograd::Ops::Add#backward)
      def backward(grad_output)
        a = @inputs.first
        bk = @backend
        g = grad_output.is_a?(Tensor) ? grad_output.data : grad_output
        a.accumulate_grad(bk.transpose(bk.inv(a.data), 1, 0) * g)
      end
    end
  end

  class << self
    # x with a x = b (see Ops::Solve): Maurograd.solve(a, b).
    #
    # @param a [Tensor] [n, n], invertible
    # @param b [Tensor] [n] or [n, k]
    # @return [Tensor] x, of b's shape
    # @raise [ArgumentError] if a isn't square or b's shape doesn't match it
    def solve(a, b)
      Ops::Solve.apply(a, b)
    end
  end
end
