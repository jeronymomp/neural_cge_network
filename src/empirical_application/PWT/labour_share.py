"""
External validation with real data: the output elasticity of labour vs. the PWT labour share.

Under constant returns and competitive factor markets, the output elasticity of effective
labour in Y = A_it F(K, H) equals the labour share.  The labour share is measured
independently in national accounts (PWT `labsh`) and is never used in estimation, so it
serves as an external benchmark for the estimated elasticity.

Data: PWT 10, 1990-2019, Y = rgdpna, K = rnna, H = emp * hc.  With CRS imposed,
    y_it = Y/H = exp(c_i + d_t) * f(k_it),   k = K/H,   e_H = 1 - d ln f / d ln k.

Estimators (all with country and year fixed effects):
  * OLS on logs (within estimator), s.e. clustered by country;
  * PPML, s.e. clustered by country;
  * Neural IOM: f is a two-layer Cobb-Douglas network, the fixed effects are a
    multiplicative term exp(c_i + d_t); trained by least squares in levels to convergence
    (10 initialisations); s.e. by a country-cluster bootstrap.

Usage: python -m src.empirical_application.PWT.labour_share
Output: results/pwt/labour_share.csv, results/pwt/labour_share_table.tex
"""
import copy
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import statsmodels.api as sm

from src.functions.feature_impact import neural_iom_elasticities
from src.functions.log_cobb_douglas_act_function import CobbDouglasLogActivationFunction

YEARS = range(1990, 2020)
OUT = os.path.join(ROOT, "results", "pwt")


def load():
    d = pd.read_excel(os.path.join(ROOT, "src", "empirical_application", "pwt_data.xlsx"))
    d = d[d.year.isin(YEARS)][["countrycode", "year", "rgdpna", "rnna", "emp", "hc", "labsh"]]
    d = d.dropna()
    d = d[(d[["rgdpna", "rnna", "emp", "hc", "labsh"]] > 0).all(axis=1)].copy()
    d["H"] = d.emp * d.hc
    d["y"] = d.rgdpna / d.H
    d["k"] = d.rnna / d.H
    d = d.groupby("countrycode").filter(lambda g: len(g) >= 10)   # >= 10 years per country
    d["ci"] = d.countrycode.astype("category").cat.codes
    d["ti"] = (d.year - d.year.min()).astype(int)
    return d.reset_index(drop=True)


def design(d):
    D = pd.get_dummies(d[["countrycode"]].astype(str), drop_first=True, dtype=float)
    T = pd.get_dummies(d.year.astype(str), prefix="yr", drop_first=True, dtype=float)
    return pd.concat([pd.Series(np.log(d.k.values), name="lnk"), D, T], axis=1).assign(const=1.0)


def ols_fe(d):
    Z = design(d)
    r = sm.OLS(np.log(d.y.values), Z).fit(cov_type="cluster", cov_kwds={"groups": d.ci.values})
    return 1 - r.params["lnk"], r.bse["lnk"]


def ppml_fe(d):
    Z = design(d)
    r = sm.GLM(d.y.values / d.y.mean(), Z, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": d.ci.values})
    return 1 - r.params["lnk"], r.bse["lnk"]


class IOMFE(nn.Module):
    """y_hat = exp(c_i + d_t) * IOM(k / k_max); IOM: Cobb-Douglas layers 1 -> h -> 1."""
    def __init__(self, n_c, n_t, k_max, init_c, h=2):
        super().__init__()
        self.k_max = float(k_max)
        self.iom = nn.Sequential(CobbDouglasLogActivationFunction(1, h, 0),
                                 CobbDouglasLogActivationFunction(h, 1, 0))
        self.c = nn.Embedding(n_c, 1)
        self.t = nn.Embedding(n_t, 1)
        with torch.no_grad():
            self.c.weight.copy_(torch.as_tensor(init_c, dtype=torch.float32).reshape(-1, 1))
            self.t.weight.zero_()

    def forward(self, k, ci, ti):
        return self.iom(k / self.k_max) * torch.exp(self.c(ci) + self.t(ti))


def tensors(d, scale):
    return (torch.tensor(d.k.values, dtype=torch.float32).reshape(-1, 1),
            torch.tensor(d.ci.values, dtype=torch.long),
            torch.tensor(d.ti.values, dtype=torch.long),
            torch.tensor(d.y.values / scale, dtype=torch.float32).reshape(-1, 1))


def train(model, k, ci, ti, y, epochs, lr=2e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(k, ci, ti), y)
        loss.backward()
        opt.step()
    return model, float(loss.detach())


def iom_fe(d, n_init=10, epochs=10000, B=50, epochs_boot=3000):
    scale = d.y.mean()
    k, ci, ti, y = tensors(d, scale)
    n_c, n_t = int(d.ci.max()) + 1, int(d.ti.max()) + 1
    init_c = np.log(d.groupby("ci").y.mean().values / scale)
    fits = []
    for s in range(n_init):
        torch.manual_seed(s)
        m, loss = train(IOMFE(n_c, n_t, d.k.max(), init_c), k, ci, ti, y, epochs)
        fits.append((loss, m, 1 - float(neural_iom_elasticities(m.iom, 0)[0])))
    fits.sort(key=lambda f: f[0])
    best_loss, best, e_best = fits[0]
    e_all = np.array([f[2] for f in fits])

    # country-cluster bootstrap, warm start from the best fit
    rng = np.random.default_rng(0)
    countries = d.ci.unique()
    boot = []
    for b in range(B):
        draw = rng.choice(countries, len(countries), replace=True)
        parts = []
        for new_id, c in enumerate(draw):
            g = d[d.ci == c].copy()
            g["ci_boot"] = new_id
            g["ci_orig"] = c
            parts.append(g)
        db = pd.concat(parts, ignore_index=True)
        m = IOMFE(len(draw), n_t, d.k.max(), np.zeros(len(draw)))
        m.iom.load_state_dict(best.iom.state_dict())
        with torch.no_grad():
            m.c.weight.copy_(best.c.weight[torch.as_tensor(db.groupby("ci_boot").ci_orig.first().values.astype(np.int64))])
            m.t.weight.copy_(best.t.weight)
        kb, _, tb, yb = tensors(db, scale)
        cb = torch.tensor(db.ci_boot.values, dtype=torch.long)
        m, _ = train(m, kb, cb, tb, yb, epochs_boot)
        boot.append(1 - float(neural_iom_elasticities(m.iom, 0)[0]))
        print(f"  bootstrap {b + 1}/{B}: e_H = {boot[-1]:.3f}", flush=True)
    return e_best, float(np.std(boot, ddof=1)), e_all, np.array(boot)


def write_table(res, d):
    labsh_mean, labsh_wmean = res.labsh_mean.iloc[0], res.labsh_output_weighted.iloc[0]
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Output Elasticity of Labour vs.\ the Labour Share (PWT, "
             rf"{d.year.min()}--{d.year.max()})}}",
             r"\label{tab:pwt_labour_share}", r"\begin{tabular}{lcc}", r"\toprule",
             r"\textbf{Method} & \textbf{$\hat e_H$} & \textbf{s.e.} \\", r"\midrule"]
    for _, r in res.iterrows():
        lines.append(rf"{r.method} & {r.e_H:.3f} & {r.se:.3f} \\")
    lines += [r"\midrule",
              rf"Labour share, sample mean & {labsh_mean:.3f} & -- \\",
              rf"Labour share, output-weighted mean & {labsh_wmean:.3f} & -- \\",
              r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\noindent{\scriptsize Notes: $Y/H = e^{c_i + d_t} f(K/H)$ with "
              r"constant returns imposed, $H$ = employment $\times$ human capital index; "
              rf"{len(d)} country-years, {d.ci.nunique()} countries. $\hat e_H = 1 - "
              r"\partial\ln f/\partial\ln(K/H)$. Standard errors clustered by country (OLS, PPML) "
              r"or from a 50-replication country-cluster bootstrap (Neural IOM, FNN). For the FNN, "
              r"$\partial\ln f/\partial\ln(K/H)$ varies across observations and is averaged over "
              r"the sample (autograd). The labour share is not used in estimation.}",
              r"\end{table}"]
    open(os.path.join(OUT, "labour_share_table.tex"), "w").write("\n".join(lines))


def main():
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)
    d = load()
    labsh_mean = d.labsh.mean()
    labsh_wmean = np.average(d.labsh, weights=d.rgdpna)
    print(f"obs {len(d)}, countries {d.ci.nunique()}, years {d.year.min()}-{d.year.max()}")
    print(f"mean labsh {labsh_mean:.3f}; output-weighted {labsh_wmean:.3f}")

    rows = []
    e, s = ols_fe(d)
    rows.append(dict(method="OLS on logs, FE", e_H=e, se=s))
    print(rows[-1], flush=True)
    e, s = ppml_fe(d)
    rows.append(dict(method="PPML, FE", e_H=e, se=s))
    print(rows[-1], flush=True)
    e, s, e_all, boot = iom_fe(d)
    rows.append(dict(method="Neural IOM, FE", e_H=e, se=s,
                     init_min=e_all.min(), init_max=e_all.max()))
    print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res["labsh_mean"] = labsh_mean
    res["labsh_output_weighted"] = labsh_wmean
    res["n_obs"] = len(d)
    res["n_countries"] = d.ci.nunique()
    res.to_csv(os.path.join(OUT, "labour_share.csv"), index=False)
    np.savetxt(os.path.join(OUT, "iom_bootstrap.txt"), boot)

    write_table(res, d)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
