require_relative "../tensor"

module Maurograd
  # Loss functions, as autograd ops that return a scalar: each class
  # follows the protocol of Maurograd::Ops, and .apply is the entry point.
  module Losses
    # Binary Cross-Entropy (BCE) loss for probabilities.
    #
    # We implement BCE as a dedicated Op for two reasons:
    # 1) Didactic clarity: BCE has a "canonical" formula and a simple closed-form gradient.
    # 2) We avoid requiring Log/Exp Ops in the core right now, keeping the early framework small.
    #
    # Formula (mean over all elements):
    #   L = - mean( y * log(p + eps) + (1 - y) * log(1 - p + eps) )
    #
    # Gradient w.r.t. p:
    #   dL/dp = (1/N) * ( (1 - y)/(1 - p + eps) - y/(p + eps) )
    # and then multiply by upstream grad_output (scalar).
    #
    # For logits, prefer Losses::BCEWithLogits, which is stable without an
    # epsilon.
    class BCE
      # @param pred [Tensor] probabilities, in [0, 1], any shape
      # @param target [Tensor] of pred's shape, in [0, 1]
      # @param eps [Float] a small constant for numerical stability
      # @return [Tensor] the mean loss, a scalar
      # @raise [RuntimeError] if the shapes differ
      def self.apply(pred, target, eps: 1e-8)
        new(pred, target, eps: eps).forward
      end

      attr_reader :inputs

      # Builds the op without running it: use .apply.
      #
      # @private
      def initialize(pred, target, eps: 1e-8)
        @inputs = [pred, target]
        @eps = eps
        @p = nil
        @y = nil
        @n_elems = nil
      end

      # (see Maurograd::Ops: the old op protocol)
      def forward
        pred, target = @inputs

        unless pred.shape == target.shape
          raise "BCE expects pred and target to have the same shape, got #{pred.shape.inspect} and #{target.shape.inspect}"
        end

        # Cache raw arrays for backward.
        @p = pred.data
        @y = target.data

        # Compute BCE in raw Numo space.
        bk = @backend = pred.backend
        term1 = @y * bk.log(@p + @eps)
        term2 = (1.0 - @y) * bk.log(1.0 - @p + @eps)

        @n_elems = term1.size
        loss_data = -bk.sum(term1 + term2) / @n_elems.to_f

        requires_grad = Ops.requires_grad?(pred, target)
        out = Tensor.new(loss_data, requires_grad: requires_grad, backend: @inputs.first.backend)
        out.creator = self if requires_grad
        out
      end

      # (see Maurograd::Ops: the old op protocol)
      def backward(grad_output)
        pred, target = @inputs

        gout = grad_output.is_a?(Tensor) ? grad_output.data : grad_output

        # dL/dp (mean reduction) times upstream gradient.
        #
        # dL/dp = (1/N) * [ (1-y)/(1-p+eps) - y/(p+eps) ]
        inv_n = 1.0 / @n_elems.to_f
        dldp = inv_n * ((1.0 - @y) / (1.0 - @p + @eps) - (@y / (@p + @eps)))
        gpred = gout * dldp

        if pred.requires_grad
          pred.accumulate_grad(gpred)
        end

        # Optional: gradient w.r.t. target (rarely used in practice),
        # but we implement it for completeness.
        #
        # dL/dy = -(1/N) * [ log(p+eps) - log(1-p+eps) ]
        if target.requires_grad
          dldy = -inv_n * (@backend.log(@p + @eps) - @backend.log(1.0 - @p + @eps))
          gtgt = gout * dldy
          target.accumulate_grad(gtgt)
        end
      end
    end
  end
end
