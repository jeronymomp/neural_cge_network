"""
Prototype for "option B": layers that are positive combinations of Cobb-Douglas technologies.

Layer  (input x in R^n_+, K technologies, m outputs):
    u_k(x)  = exp(b_k + sum_j alpha_kj ln x_j)                 (Cobb-Douglas technology k)
    y_i(x)  = sum_k w_ik u_k(x),           w_ik >= 0            (output i aggregates technologies)

Local elasticity of the layer (exact, closed form):
    d ln y_i / d ln x_j = sum_k s_ik(x) alpha_kj,   s_ik(x) = w_ik u_k(x) / y_i(x)
i.e.  E_layer(x) = S(x) A  : technology shares times technology elasticities.
For a stack of layers the chain rule gives
    E(x) = S^(L)(x) A^(L) ... S^(1)(x) A^(1),
a share-weighted generalisation of Property 1 (which is the special case S = I).

Theory restrictions imposed exactly when crs=True (alpha = softmax(raw), rows >= 0 summing to 1):
    * every u_k is concave, increasing and homogeneous of degree 1;
    * y_i (non-negative combination) is concave, increasing, homogeneous of degree 1;
    * compositions of concave non-decreasing HD1 maps are concave, increasing and HD1;
  so the whole network is a neoclassical CRS production function, and the elasticities
  are non-negative and sum to one at every x (Euler).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CDMixtureLayer(nn.Module):
    """ces_aggregation=False : y_i = sum_k w_ik u_k                       (sigma >= 1 only)
       ces_aggregation=True  : y_i = (sum_k w_ik u_k^rho_i)^(1/rho_i),  rho_i = 1 - softplus(.) < 1
    Shares s_ik = w_ik u_k^rho / sum_l w_il u_l^rho, local elasticity S(x) A in both cases, and
    d E_ij / d ln x_j = rho_i * Var_s(alpha_.j):  rho < 0 allows complementarity (sigma < 1)."""
    def __init__(self, n_in, n_tech, n_out, crs=True, eps=1e-6, ces_aggregation=False):
        super().__init__()
        self.crs = crs
        self.eps = eps
        self.ces = ces_aggregation
        if ces_aggregation:
            self.rho_raw = nn.Parameter(torch.zeros(n_out))     # rho = 1 - softplus(0) ~ 0.31
        if crs:
            self.alpha_raw = nn.Parameter(0.5 * torch.randn(n_tech, n_in))
        else:
            self.alpha_raw = nn.Parameter((1.0 + 0.5 * torch.randn(n_tech, n_in)) / n_in)
        self.b = nn.Parameter(0.1 * torch.randn(n_tech))
        self.w_raw = nn.Parameter(torch.randn(n_out, n_tech) * 0.1 - 1.0)

    def alpha(self):
        return torch.softmax(self.alpha_raw, dim=1) if self.crs else self.alpha_raw

    def w(self):
        return F.softplus(self.w_raw)

    def forward(self, x, return_parts=False):
        lx = torch.log(torch.clamp(x, min=self.eps))
        log_u = lx @ self.alpha().T + self.b                 # (B, K)
        # log-sum-exp for numerical stability: y_i = sum_k w_ik exp(log_u_k)
        log_w = torch.log(self.w() + 1e-12)                   # (m, K)
        if self.ces:
            rho = 1.0 - F.softplus(self.rho_raw)              # (m,), rho < 1
            # keep |rho| away from 0 (rho -> 0 is the Cobb-Douglas limit; avoid 1/rho blow-up)
            rho = torch.where(rho.abs() < 1e-3, torch.full_like(rho, 1e-3), rho)
            z = rho[None, :, None] * log_u.unsqueeze(1) + log_w.unsqueeze(0)
            log_y = torch.logsumexp(z, dim=2) / rho[None, :]
        else:
            z = log_u.unsqueeze(1) + log_w.unsqueeze(0)       # (B, m, K)
            log_y = torch.logsumexp(z, dim=2)                 # (B, m)
        if return_parts:
            shares = torch.softmax(z, dim=2)                  # s_ik(x), (B, m, K)
            return log_y, shares
        return torch.exp(log_y)

    def local_elasticity(self, x):
        """E_layer(x) = S(x) A, shape (B, m, n)."""
        _, S = self.forward(x, return_parts=True)
        return S @ self.alpha()


class CDMixtureNet(nn.Module):
    """Stack of CD-mixture layers; scalar output.  Inputs are rescaled by fixed constants
    (pure rescaling: elasticities unchanged)."""
    def __init__(self, n_in, hidden=(8,), n_tech=8, crs=True, x_scale=None, ces_aggregation=False):
        super().__init__()
        sizes = [n_in] + list(hidden) + [1]
        self.layers = nn.ModuleList(
            CDMixtureLayer(sizes[i], n_tech, sizes[i + 1], crs=crs, ces_aggregation=ces_aggregation)
            for i in range(len(sizes) - 1))
        self.register_buffer("x_scale", torch.ones(n_in) if x_scale is None
                             else torch.as_tensor(x_scale, dtype=torch.float32))

    def forward(self, x):
        h = x / self.x_scale
        for layer in self.layers:
            h = layer(h)
        return h                                              # level output (B, 1)

    def log_forward(self, x):
        return torch.log(self.forward(x))

    def local_elasticity(self, x):
        """Exact E(x) = S^(L)A^(L) ... S^(1)A^(1), shape (B, n_in) for scalar output."""
        h = x / self.x_scale
        E = None
        for layer in self.layers:
            El = layer.local_elasticity(h)                     # (B, m, n)
            E = El if E is None else El @ E
            h = layer(h)
        return E[:, 0, :]
