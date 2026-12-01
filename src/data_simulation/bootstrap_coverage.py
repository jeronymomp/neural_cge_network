"""
Inference for the Neural IOM elasticities: nonparametric bootstrap and coverage study.

For experiments 1 (Cobb-Douglas, homoskedastic) and 2 (heteroskedastic) of
run_simulation.py, with n = 1000, each trial
  1. draws a sample, fits the Neural IOM (one hidden Cobb-Douglas layer with p units,
     Adam, full batch, MSE in levels, trained to convergence),
  2. re-fits it on B bootstrap resamples (warm start from the full-sample fit),
  3. builds 95% percentile and normal (bootstrap s.e.) intervals for each elasticity,
and records whether each interval contains the true elasticity.  PPML and OLS on logs
with HC1 standard errors are reported as references.

Usage: python -m src.data_simulation.bootstrap_coverage --trials 30 --B 50
Output: results/bootstrap/coverage_exp<k>.csv (one row per trial x method x coefficient)
"""
import argparse
import copy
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
import statsmodels.api as sm

from src.data_simulation.run_simulation import generate, EXPERIMENTS
from src.functions.feature_impact import neural_iom_elasticities
from src.functions.log_cobb_douglas_act_function import CobbDouglasLogActivationFunction
from src.functions.neural_network_function import Affine

Z95 = 1.959964


def build_iom(X, p):
    x_max = torch.from_numpy(X.max(0)).float()
    return nn.Sequential(Affine(torch.zeros_like(x_max), x_max),
                         CobbDouglasLogActivationFunction(p, p, 0),
                         CobbDouglasLogActivationFunction(p, 1, 0))


def train(model, X, y, epochs, lr=2e-2):
    Xt, yt = torch.from_numpy(X).float(), torch.from_numpy(y).float().reshape(-1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(Xt), yt)
        loss.backward()
        opt.step()
    return model


def elast(model):
    # the first module is the input scaling (no exponents); skip it
    return neural_iom_elasticities(nn.Sequential(*list(model)[1:]), 0)


def run(experiment, trial, n, B, epochs, epochs_boot):
    seed = 7_000_003 * experiment + trial
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X, y, truth, _ = generate(EXPERIMENTS[experiment][0], False, n, rng)
    p = X.shape[1]
    rows = []

    t0 = time.time()
    base = train(build_iom(X, p), X, y, epochs)
    e_hat = elast(base)
    boot = np.empty((B, p))
    for b in range(B):
        idx = rng.integers(0, n, n)
        m = copy.deepcopy(base)
        boot[b] = elast(train(m, X[idx], y[idx], epochs_boot))
    se = boot.std(axis=0, ddof=1)
    lo_p, hi_p = np.percentile(boot, [2.5, 97.5], axis=0)
    t_iom = time.time() - t0

    def add(method, est, lo, hi):
        for j in range(p):
            rows.append(dict(experiment=experiment, trial=trial, method=method, coef=j,
                             truth=truth[j], est=est[j], lo=lo[j], hi=hi[j],
                             covered=bool(lo[j] <= truth[j] <= hi[j]), width=hi[j] - lo[j]))

    add("neural_iom_percentile", e_hat, lo_p, hi_p)
    add("neural_iom_normal", e_hat, e_hat - Z95 * se, e_hat + Z95 * se)

    Zl = sm.add_constant(np.log(X))
    ppml = sm.GLM(y, Zl, family=sm.families.Poisson()).fit(cov_type="HC1")
    b, s = np.asarray(ppml.params)[1:], np.asarray(ppml.bse)[1:]
    add("ppml_hc1", b, b - Z95 * s, b + Z95 * s)
    ols = sm.OLS(np.log(y), Zl).fit(cov_type="HC1")
    b, s = np.asarray(ols.params)[1:], np.asarray(ols.bse)[1:]
    add("ols_loglog_hc1", b, b - Z95 * s, b + Z95 * s)
    print(f"[exp {experiment}] trial {trial}  iom {t_iom:.1f}s  "
          f"e_hat={np.round(e_hat, 3)} truth={np.round(truth, 3)}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="1,2")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--epochs-boot", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = os.path.join(ROOT, "results", "bootstrap")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"coverage_exp{args.experiments.replace(',', '_')}.csv")
    done = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        done = set(zip(d.experiment, d.trial))
    for e in [int(x) for x in args.experiments.split(",")]:
        for t in range(args.trials):
            if (e, t) in done:
                continue
            rows = run(e, t, args.n, args.B, args.epochs, args.epochs_boot)
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    main()
