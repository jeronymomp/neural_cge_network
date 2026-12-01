"""
Neural IOM trained to convergence (no early stopping) on the same training splits used by
solow.py.  Separates the function class (identical to OLS in logs) from the implicit
shrinkage introduced by early stopping on a very small validation set.

Usage:  python -m src.empirical_application.Solow.solow_converged --spec textbook --seeds 20
Output: results/solow/<spec>/converged.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from sklearn.linear_model import LinearRegression

from src.empirical_application.Solow.solow import load_data
from src.functions.feature_impact import neural_iom_elasticities, cosine
from src.functions.log_cobb_doulgas_neural_network_function import (
    LogCobbDouglasNeuralNetwork, LogSpaceMSELoss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=["textbook", "augmented"], required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=10000)
    args = ap.parse_args()
    torch.set_num_threads(1)

    df, cols = load_data(args.spec)
    X_lvl = df[cols].values.astype(np.float32)
    y = df["ln_y"].values.reshape(-1, 1).astype(np.float32)
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)            # same split as solow.run_seed
        torch.manual_seed(seed)
        idx = rng.permutation(len(df))
        tr = idx[:int(0.70 * len(df))]
        beta = LinearRegression().fit(np.log(X_lvl[tr]), y[tr]).coef_.ravel()
        Xt, yt = X_lvl[tr], y[tr]
        model, tl, _, _, _, _, _ = LogCobbDouglasNeuralNetwork(
            Xt, Xt, Xt, yt, yt, yt, device=torch.device("cpu")).train_model(
            hidden_layers=[len(cols)], loss_fn=LogSpaceMSELoss, normalized=0,
            epochs=args.epochs, early_stopping_patience=args.epochs,
            optimizer_kwargs={"lr": 2e-2})
        e = neural_iom_elasticities(model, 0)
        row = dict(seed=seed, final_train_loss=tl[-1], cosine=cosine(beta, e),
                   maxabsdiff=float(np.max(np.abs(e - beta))))
        row.update({f"coef_{c}": v for c, v in zip(cols, e)})
        rows.append(row)
        print(f"[{args.spec}] seed {seed}: OLS {np.round(beta, 3)}  IOM {np.round(e, 3)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "solow", args.spec, "converged.csv"),
                              index=False)


if __name__ == "__main__":
    main()
