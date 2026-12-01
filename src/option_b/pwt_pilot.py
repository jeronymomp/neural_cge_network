"""
Pilot: external validation of estimated output elasticities with the PWT labour share.

Production function Y = F(K, H), with Y = rgdpna, K = rnna, H = emp * hc (effective labour).
Under perfect competition and CRS, the output elasticity of H equals the labour share (labsh).
For each method we estimate the elasticity of H country by country and compare it with labsh.

Samples: cross-section 2019, and a pooled panel 2000-2019 (each country-year is one point;
evaluation on 2019).

Usage: python -m src.option_b.pwt_pilot
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from sklearn.linear_model import LinearRegression

from src.option_b import viability as V

V.P = 2   # two inputs (K, H)


def load(years):
    d = pd.read_excel(os.path.join(ROOT, "src", "empirical_application", "pwt_data.xlsx"))
    d = d[d.year.isin(years)][["countrycode", "year", "rgdpna", "rnna", "emp", "hc", "labsh"]].dropna()
    d = d[(d[["rgdpna", "rnna", "emp", "hc", "labsh"]] > 0).all(axis=1)]
    d["H"] = d.emp * d.hc
    return d


def crs_loglog(Xtr, ytr):
    """Cobb-Douglas with CRS imposed: ln(Y/H) = a + b ln(K/H) -> e_K = b, e_H = 1 - b."""
    m = LinearRegression().fit(np.log(Xtr[:, [0]] / Xtr[:, [1]]), ytr - np.log(Xtr[:, 1]))
    b = float(m.coef_.ravel()[0])
    return lambda X: np.tile([b, 1 - b], (len(X), 1))


def run(name, train, test, seeds=10):
    Xtr = train[["rnna", "H"]].values.astype(float)
    ytr = np.log(train.rgdpna.values)
    Xte = test[["rnna", "H"]].values.astype(float)
    labsh = test.labsh.values
    out = []
    builders = {
        "cobb_douglas_free": lambda rng: V.ols_loglog(Xtr, ytr)[0],
        "cobb_douglas_crs": lambda rng: crs_loglog(Xtr, ytr),
        "translog": lambda rng: V.translog(Xtr, ytr)[0],
        "fnn": lambda rng: V.fnn(Xtr, ytr, rng, 3000, 200)[0],
        "cdmix_ces_crs": lambda rng: V.cdmix(Xtr, ytr, rng, True, 3000, 200, ces_aggregation=True)[0],
    }
    for m, build in builders.items():
        reps = seeds if m in ("fnn", "cdmix_ces_crs") else 1
        E = []
        for s in range(reps):
            torch.manual_seed(s)
            E.append(build(np.random.default_rng(s))(Xte))
        E = np.mean(E, axis=0)                       # average over seeds (random splits/inits)
        eH, eK = E[:, 1], E[:, 0]
        out.append(dict(sample=name, method=m,
                        mean_eH=eH.mean(), mean_labsh=labsh.mean(),
                        corr_with_labsh=np.corrcoef(eH, labsh)[0, 1] if eH.std() > 1e-9 else np.nan,
                        mae_vs_labsh=np.abs(eH - labsh).mean(),
                        returns_to_scale=(eH + eK).mean(),
                        share_eH_outside_01=float(((eH < 0) | (eH > 1)).mean())))
        print(out[-1], flush=True)
    return out


def main():
    torch.set_num_threads(2)
    cs = load([2019])
    panel = load(range(2000, 2020))
    rows = run("cross-section 2019", cs, cs)
    rows += run("panel 2000-2019 (eval 2019)", panel, cs[cs.countrycode.isin(panel.countrycode)])
    res = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "option_b"), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "results", "option_b", "pwt_pilot.csv"), index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"\nN countries 2019: {len(cs)}; panel obs: {len(panel)}")


if __name__ == "__main__":
    main()
