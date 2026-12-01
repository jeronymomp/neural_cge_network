"""
Numerical check of Remark `rem:loss`: trained to convergence, a Neural IOM reproduces the
M-estimator implied by its loss.

On the same training samples as run_simulation.py (same seeds), for Experiments 1-5:
  * Neural IOM with squared error in levels  vs  NLS of y = exp(b + a' ln x) (scipy);
  * Neural IOM with Poisson deviance          vs  PPML (statsmodels GLM).
Each network has one hidden Cobb-Douglas layer with p units, full-batch Adam (lr 2e-2),
no early stopping.

Usage: python -m src.data_simulation.loss_equivalence --trials 30
Output: results/simulation/loss_equivalence.csv
"""
import argparse
import os
import random
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import statsmodels.api as sm
from scipy.optimize import least_squares

from src.data_simulation.run_simulation import (generate_with_mean, split, EXPERIMENTS,
                                                LOCAL_EXPS, LOCAL_OBS)
from src.functions.data_generator import elasticity_at_means, local_elasticities
from src.data_simulation.bootstrap_coverage import build_iom, elast


def train(model, X, y, loss, epochs, lr=2e-2):
    Xt, yt = torch.from_numpy(X).float(), torch.from_numpy(y).float().reshape(-1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    f = nn.MSELoss() if loss == "mse" else nn.PoissonNLLLoss(log_input=False, full=False)
    for _ in range(epochs):
        opt.zero_grad()
        f(model(Xt), yt).backward()
        opt.step()
    return model


def run(experiment, trial, epochs):
    dgp, distract = EXPERIMENTS[experiment]
    seed = 1_000_003 * experiment + trial                  # same as run_simulation.run_trial
    rng = np.random.default_rng(seed)
    X, y, mean_fn, _ = generate_with_mean(dgp, distract, 10_000, rng)
    truth = elasticity_at_means(mean_fn, X)
    X_tr, _, X_te, y_tr, _, _ = split(X, y, dgp, rng)
    X_tr, y_tr = X_tr.astype(float), y_tr.ravel().astype(float)
    p = X.shape[1]
    Z = sm.add_constant(np.log(X_tr))
    ppml = np.asarray(sm.GLM(y_tr, Z, family=sm.families.Poisson()).fit().params)
    nls = least_squares(lambda th: np.exp(Z @ th) - y_tr, ppml, method="lm").x
    torch.manual_seed(seed)
    iom_mse = elast(train(build_iom(X_tr, p), X_tr, y_tr, "mse", epochs))
    torch.manual_seed(seed)
    iom_poi = elast(train(build_iom(X_tr, p), X_tr, y_tr, "poisson", epochs))
    mae = lambda e: float(np.mean(np.abs(e - truth)))
    loc = {}
    if experiment in LOCAL_EXPS:
        E = local_elasticities(mean_fn, X_te[:LOCAL_OBS].astype(float))
        lm = lambda e: float(np.mean(np.abs(e[None, :] - E)))
        loc = dict(local_mae_iom_mse=lm(iom_mse), local_mae_nls=lm(nls[1:]),
                   local_mae_iom_poisson=lm(iom_poi), local_mae_ppml=lm(ppml[1:]))
    return dict(experiment=experiment, trial=trial,
                maxdiff_iom_mse_vs_nls=float(np.max(np.abs(iom_mse - nls[1:]))),
                maxdiff_iom_poisson_vs_ppml=float(np.max(np.abs(iom_poi - ppml[1:]))),
                elast_mae_iom_mse=mae(iom_mse), elast_mae_nls=mae(nls[1:]),
                elast_mae_iom_poisson=mae(iom_poi), elast_mae_ppml=mae(ppml[1:]), **loc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="1,2,3,4,5")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=5000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    path = os.path.join(ROOT, "results", "simulation", "loss_equivalence.csv")
    done = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        done = set(zip(d.experiment, d.trial))
    for e in [int(x) for x in args.experiments.split(",")]:
        for t in range(args.trials):
            if (e, t) in done:
                continue
            r = run(e, t, args.epochs)
            pd.DataFrame([r]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
