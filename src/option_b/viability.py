"""
Viability study for "option B" (CD-mixture networks with exact local elasticities).

DGPs (3 inputs, x ~ U(0.5, 3), y = f(x) * exp(e), e ~ N(0, 0.1^2)):
    ces_low   : CES, sigma = 0.5, CRS
    ces_high  : CES, sigma = 2,   CRS
    nested    : CES(CES(x1, x2; sigma=0.5), x3; sigma=2), CRS
    ces_drs   : CES, sigma = 0.5, returns to scale 0.8 (violates CRS)
Truth: local elasticities d ln f / d ln x_j at every evaluation point (autograd, float64).

Methods: OLS log-log, translog OLS, FNN on logs (autograd elasticities),
         CD-mixture with CRS restriction, CD-mixture unrestricted.
Metrics: elasticity MAE in-distribution and in extrapolation (x ~ U(3, 5)),
         test RMSE of ln y, share of points with a negative elasticity (monotonicity violation).

Usage: python -m src.option_b.viability --dgp ces_low --reps 10
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression

from src.functions.cd_mixture import CDMixtureNet
from src.functions.training import fit

P = 3


# =============================================================================
# DGPs
# =============================================================================
def ces(x, a, sigma, nu=1.0):
    rho = 1 - 1 / sigma
    return (torch.sum(a * x ** rho, dim=1)) ** (nu / rho)


def make_dgp(name, rng):
    a = torch.tensor(rng.dirichlet(np.ones(P) * 2), dtype=torch.float64)
    if name == "ces_low":
        return lambda x: ces(x, a, 0.5)
    if name == "ces_high":
        return lambda x: ces(x, a, 2.0)
    if name == "ces_drs":
        return lambda x: ces(x, a, 0.5, nu=0.8)
    if name == "nested":
        a1 = torch.tensor(rng.dirichlet([2, 2]), dtype=torch.float64)
        a2 = torch.tensor(rng.dirichlet([2, 2]), dtype=torch.float64)
        def f(x):
            inner = ces(x[:, :2], a1, 0.5)
            return ces(torch.stack([inner, x[:, 2]], dim=1), a2, 2.0)
        return f
    raise ValueError(name)


def true_elasticity(f, x):
    x = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    g, = torch.autograd.grad(torch.log(f(x)).sum(), x)
    return (g * x).detach().numpy()


# =============================================================================
# Estimators (all return a function X -> elasticities, and X -> predicted ln y)
# =============================================================================
def ols_loglog(Xtr, ytr):
    m = LinearRegression().fit(np.log(Xtr), ytr)
    return (lambda X: np.tile(m.coef_.ravel(), (len(X), 1)),
            lambda X: m.predict(np.log(X)).ravel())


def translog_design(X):
    L = np.log(X)
    cols = [L] + [0.5 * L[:, [j]] * L[:, [k]] * (1 if j == k else 2)
                  for j in range(P) for k in range(j, P)]
    return np.hstack(cols)


def translog(Xtr, ytr):
    m = LinearRegression().fit(translog_design(Xtr), ytr)
    c = m.coef_.ravel()
    b = c[:P]
    C = np.zeros((P, P))
    idx = P
    for j in range(P):
        for k in range(j, P):
            C[j, k] = C[k, j] = c[idx]
            idx += 1
    return (lambda X: b + np.log(X) @ C,
            lambda X: m.predict(translog_design(X)).ravel())


def _split(X, y, rng):
    idx = rng.permutation(len(y))
    k = max(int(0.8 * len(y)), len(y) - 2000)
    return idx[:k], idx[k:]


def fnn(Xtr, ytr, rng, max_epochs, patience):
    tr, va = _split(Xtr, ytr, rng)
    L = torch.tensor(np.log(Xtr), dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
    mu, sd = L[tr].mean(0), L[tr].std(0)
    ym, ys = Y[tr].mean(), Y[tr].std()
    net = nn.Sequential(nn.Linear(P, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
    model = lambda Z: net((Z - mu) / sd) * ys + ym
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = lambda p, t: nn.functional.mse_loss(p / ys, t / ys)

    class W(nn.Module):
        def __init__(s):
            super().__init__(); s.net = net
        def forward(s, Z):
            return model(Z)
    w = W()
    fit(w, crit, opt, L[tr], Y[tr], L[va], Y[va], epochs=max_epochs,
        early_stopping_patience=patience)

    def elas(X):
        Z = torch.tensor(np.log(X), dtype=torch.float32, requires_grad=True)
        g, = torch.autograd.grad(w(Z).sum(), Z)
        return g.numpy()
    def pred(X):
        with torch.no_grad():
            return w(torch.tensor(np.log(X), dtype=torch.float32)).numpy().ravel()
    return elas, pred


class _NonnegLinear(nn.Module):
    """Linear layer with non-negative weights (softplus) and optionally non-negative bias."""
    def __init__(self, n_in, n_out, nonneg_bias=True):
        super().__init__()
        self.w_raw = nn.Parameter(torch.randn(n_out, n_in) * 0.5 - 3.0)   # small init: avoids blow-up of the linear negative branch
        self.b_raw = nn.Parameter(torch.full((n_out,), -3.0) if nonneg_bias else torch.zeros(n_out))
        self.nonneg_bias = nonneg_bias

    def forward(self, h):
        b = nn.functional.softplus(self.b_raw) if self.nonneg_bias else self.b_raw
        return h @ nn.functional.softplus(self.w_raw).T + b


def _celu_concave(t, alpha=1.0):
    """Concave ELU of Wei, Sang, Prokhorov & Ma (2026), eq. (10): t for t<0, -alpha(e^{-t}-1) for t>=0."""
    return torch.where(t < 0, t, -alpha * (torch.exp(-t) - 1))


def snn_celu(Xtr, ytr, rng, max_epochs, patience):
    """Shape-aware DNN (their Theorem 1): log inputs, non-negative weights and biases in the
    hidden layers, concave non-decreasing activation with sigma(0)=0 -> monotone and concave
    in log inputs.  Hidden layers [32, 16]; output layer non-negative weights + free intercept.
    Trained by MSE on ln y (our noise is symmetric, so no stochastic-frontier likelihood)."""
    tr, va = _split(Xtr, ytr, rng)
    L = torch.tensor(np.log(Xtr), dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
    mu, sd = L[tr].mean(0), L[tr].std(0)          # positive rescaling keeps monotonicity/concavity

    class SNN(nn.Module):
        def __init__(s):
            super().__init__()
            s.l1, s.l2 = _NonnegLinear(P, 32), _NonnegLinear(32, 16)
            s.out = _NonnegLinear(16, 1, nonneg_bias=False)
        def forward(s, Z):
            h = _celu_concave(s.l1((Z - mu) / sd))
            h = _celu_concave(s.l2(h))
            return s.out(h)
    w = SNN()
    with torch.no_grad():
        w.out.b_raw.fill_(float(Y[tr].mean()))    # start at the mean of ln y
    opt = torch.optim.Adam(w.parameters(), lr=1e-2)
    fit(w, nn.MSELoss(), opt, L[tr], Y[tr], L[va], Y[va], epochs=max_epochs,
        early_stopping_patience=patience)

    def elas(X):
        Z = torch.tensor(np.log(X), dtype=torch.float32, requires_grad=True)
        g, = torch.autograd.grad(w(Z).sum(), Z)
        return g.numpy()
    def pred(X):
        with torch.no_grad():
            return w(torch.tensor(np.log(X), dtype=torch.float32)).numpy().ravel()
    return elas, pred


def cdmix(Xtr, ytr, rng, crs, max_epochs, patience, ces_aggregation=False):
    tr, va = _split(Xtr, ytr, rng)
    X = torch.tensor(Xtr, dtype=torch.float32)
    Y = torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
    class LogOut(nn.Module):
        def __init__(s, net):
            super().__init__(); s.net = net
        def forward(s, Z):
            return s.net.log_forward(Z)

    # With CES aggregation the loss has (at least) two basins, rho > 0 (substitutes) and
    # rho < 0 (complements), and gradient descent does not cross rho = 0.  We therefore start
    # from both signs (rho_raw = 0 -> rho = 0.31; rho_raw = 3 -> rho = -2.05) and keep the
    # model with the lowest validation loss.
    best = None
    for rho_raw in ([0.0, 3.0] if ces_aggregation else [None]):
        net = CDMixtureNet(P, hidden=(4,), n_tech=8, crs=crs, x_scale=X[tr].max(0).values,
                           ces_aggregation=ces_aggregation)
        if rho_raw is not None:
            with torch.no_grad():
                for layer in net.layers:
                    layer.rho_raw.fill_(rho_raw)
        cand = LogOut(net)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        _, _, val = fit(cand, nn.MSELoss(), opt, X[tr], Y[tr], X[va], Y[va], epochs=max_epochs,
                        early_stopping_patience=patience)
        if best is None or val < best[0]:
            best = (val, cand, net)
    _, w, net = best

    def elas(Xe):
        with torch.no_grad():
            return net.local_elasticity(torch.tensor(Xe, dtype=torch.float32)).numpy()
    def pred(Xe):
        with torch.no_grad():
            return w(torch.tensor(Xe, dtype=torch.float32)).numpy().ravel()
    return elas, pred


# =============================================================================
# Driver
# =============================================================================
def run(dgp, reps, sizes, max_epochs, patience, only=None):
    out = os.path.join(ROOT, "results", "option_b")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{dgp}.csv" if only is None else f"{dgp}__{'_'.join(only)}.csv")
    rows = []
    for n in sizes:
        for r in range(reps):
            seed = 10_000 * sizes.index(n) + r + 7919 * len(dgp)
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            f = make_dgp(dgp, rng)
            Xtr = rng.uniform(0.5, 3, size=(n, P))
            ytr = np.log(f(torch.tensor(Xtr)).numpy()) + rng.normal(0, 0.1, n)
            Xin = rng.uniform(0.5, 3, size=(2000, P))
            Xout = rng.uniform(3, 5, size=(2000, P))
            e_in, e_out = true_elasticity(f, Xin), true_elasticity(f, Xout)
            yin = np.log(f(torch.tensor(Xin)).numpy())

            methods = {
                "ols_loglog": lambda: ols_loglog(Xtr, ytr),
                "translog": lambda: translog(Xtr, ytr),
                "fnn": lambda: fnn(Xtr, ytr, rng, max_epochs, patience),
                "cdmix_crs": lambda: cdmix(Xtr, ytr, rng, True, max_epochs, patience),
                "cdmix_free": lambda: cdmix(Xtr, ytr, rng, False, max_epochs, patience),
                # independent split rng so that adding this method does not change the others
                "cdmix_ces": lambda: cdmix(Xtr, ytr, np.random.default_rng(seed + 1), True,
                                           max_epochs, patience, ces_aggregation=True),
                "snn_celu": lambda: snn_celu(Xtr, ytr, np.random.default_rng(seed + 2),
                                             max_epochs, patience),
            }
            if only is None:
                methods.pop("cdmix_ces"); methods.pop("snn_celu")
            else:
                methods = {k: v for k, v in methods.items() if k in only}
            for m, build in methods.items():
                t0 = time.time()
                elas, pred = build()
                Ein, Eout = elas(Xin), elas(Xout)
                rows.append(dict(
                    dgp=dgp, n=n, rep=r, method=m,
                    elast_mae_in=float(np.abs(Ein - e_in).mean()),
                    elast_mae_out=float(np.abs(Eout - e_out).mean()),
                    rmse_in=float(np.sqrt(np.mean((pred(Xin) - yin) ** 2))),   # vs noiseless ln f
                    neg_elast_share_in=float((Ein < 0).any(axis=1).mean()),
                    neg_elast_share_out=float((Eout < 0).any(axis=1).mean()),
                    seconds=time.time() - t0))
            print(f"[{dgp}] n={n} rep={r} " + " ".join(
                f"{x['method']}={x['elast_mae_in']:.3f}" for x in rows[-len(methods):]), flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgp", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--sizes", default="100,1000,10000")
    ap.add_argument("--max-epochs", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", default=None, help="comma-separated subset of methods")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run(a.dgp, a.reps, [int(s) for s in a.sizes.split(",")], a.max_epochs, a.patience,
        None if a.only is None else a.only.split(","))


if __name__ == "__main__":
    main()
