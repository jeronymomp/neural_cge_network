# =============================================================================
# Packages
# =============================================================================
import torch
import torch.nn as nn


# =============================================================================
# Cobb-Douglas (log-space) layer
# =============================================================================
class CobbDouglasLogActivationFunction(nn.Module):
    """Neural IOM layer: y_k = exp(b_k + sum_i alpha_ki * ln x_i).

    normalized == 1 : alphas = softmax(raw, dim=1)  (CRS: alpha >= 0, rows sum to 1)
    normalized == 0 : alphas = raw                   (unconstrained elasticities)

    Initialisation (changed): in the unconstrained case every row starts at
    (1 + 0.1 * N(0,1)) / input_dim, i.e. close to a constant-returns geometric
    mean.  The previous U(0, 0.1) initialisation made the product of the layer
    matrices shrink geometrically with depth, so deep Neural IOMs started with
    (and gradients were driven by) near-zero global elasticities.
    """
    def __init__(self, input_dim, output_dim, normalized, eps=1e-6):
        super().__init__()
        if normalized == 0:
            init = (1.0 + 0.1 * torch.randn(output_dim, input_dim)) / input_dim
        else:
            init = torch.rand(output_dim, input_dim) * 0.1
        self.alphas = nn.Parameter(init)                     # (output_dim, input_dim)
        self.bias = nn.Parameter(torch.zeros(output_dim))   # ln(TFP)
        self.normalized = normalized
        self.eps = eps

    def effective_alphas(self):
        if self.normalized == 0:
            return self.alphas
        return torch.softmax(self.alphas, dim=1)

    def forward(self, x):
        log_x = torch.log(torch.clamp(x, min=self.eps))      # (batch, input_dim)
        # bias inside the exponential -> multiplicative TFP term A = exp(b)
        dot = log_x @ self.effective_alphas().T + self.bias  # (batch, output_dim)
        return torch.exp(dot)

# =============================================================================
# =============================================================================
