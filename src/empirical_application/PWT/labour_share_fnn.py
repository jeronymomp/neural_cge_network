"""
FNN comparator for the labour-share validation (labour_share.py).

Same model as the Neural IOM with fixed effects, y = exp(c_i + d_t) * f(k), but f is a
feedforward network (1 -> 16 -> 16 -> 1, tanh, softplus output) of ln(k / k_max).  Its
elasticity d ln f / d ln k varies with k; e_H = 1 - its sample average (autograd).
Least squares in levels, 10 initialisations, 50-replication country-cluster bootstrap.

Appends the row "FNN autograd, FE" to results/pwt/labour_share.csv and rewrites the table.
Usage: python -m src.empirical_application.PWT.labour_share_fnn
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.empirical_application.PWT.labour_share import (OUT, load, tensors, train,
                                                         write_table)


class FNNFE(nn.Module):
    def __init__(self, n_c, n_t, k_max, init_c, h=16):
        super().__init__()
        self.k_max = float(k_max)
        self.f = nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(),
                               nn.Linear(h, 1), nn.Softplus())
        self.c = nn.Embedding(n_c, 1)
        self.t = nn.Embedding(n_t, 1)
        with torch.no_grad():
            self.c.weight.copy_(torch.as_tensor(init_c, dtype=torch.float32).reshape(-1, 1))
            self.t.weight.zero_()

    def forward(self, k, ci, ti):
        return self.f(torch.log(k / self.k_max)) * torch.exp(self.c(ci) + self.t(ti))


def e_H(model, k):
    """1 - sample mean of d ln f / d ln k."""
    lk = torch.log(k / model.k_max).clone().requires_grad_(True)
    lf = torch.log(model.f(lk))
    g, = torch.autograd.grad(lf.sum(), lk)
    return 1 - float(g.mean())


def fnn_fe(d, n_init=10, epochs=10000, B=50, epochs_boot=3000, lr=1e-2):
    scale = d.y.mean()
    k, ci, ti, y = tensors(d, scale)
    n_c, n_t = int(d.ci.max()) + 1, int(d.ti.max()) + 1
    init_c = np.log(d.groupby("ci").y.mean().values / scale)
    fits = []
    for s in range(n_init):
        torch.manual_seed(s)
        m, loss = train(FNNFE(n_c, n_t, d.k.max(), init_c), k, ci, ti, y, epochs, lr)
        fits.append((loss, m, e_H(m, k)))
        print(f"  init {s}: loss {loss:.5f}, e_H {fits[-1][2]:.3f}", flush=True)
    fits.sort(key=lambda f: f[0])
    _, best, e_best = fits[0]
    e_all = np.array([f[2] for f in fits])

    rng = np.random.default_rng(0)
    countries = d.ci.unique()
    boot = []
    for b in range(B):
        draw = rng.choice(countries, len(countries), replace=True)
        db = pd.concat([d[d.ci == c].assign(ci_boot=i, ci_orig=c) for i, c in enumerate(draw)],
                       ignore_index=True)
        m = FNNFE(len(draw), n_t, d.k.max(), np.zeros(len(draw)))
        m.f.load_state_dict(best.f.state_dict())
        with torch.no_grad():
            idx = db.groupby("ci_boot").ci_orig.first().values.astype(np.int64)
            m.c.weight.copy_(best.c.weight[torch.as_tensor(idx)])
            m.t.weight.copy_(best.t.weight)
        kb, _, tb, yb = tensors(db, scale)
        cb = torch.tensor(db.ci_boot.values, dtype=torch.long)
        m, _ = train(m, kb, cb, tb, yb, epochs_boot, lr)
        boot.append(e_H(m, kb))
        print(f"  bootstrap {b + 1}/{B}: e_H = {boot[-1]:.3f}", flush=True)
    return e_best, float(np.std(boot, ddof=1)), e_all, np.array(boot)


def main():
    torch.set_num_threads(2)
    d = load()
    e, s, e_all, boot = fnn_fe(d)
    path = os.path.join(OUT, "labour_share.csv")
    res = pd.read_csv(path)
    res = res[res.method != "FNN autograd, FE"]
    row = dict(method="FNN autograd, FE", e_H=e, se=s, init_min=e_all.min(), init_max=e_all.max())
    for c in ["labsh_mean", "labsh_output_weighted", "n_obs", "n_countries"]:
        row[c] = res[c].iloc[0]
    res = pd.concat([res, pd.DataFrame([row])], ignore_index=True)
    res.to_csv(path, index=False)
    np.savetxt(os.path.join(OUT, "fnn_bootstrap.txt"), boot)
    write_table(res, d)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
