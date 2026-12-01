"""
Monte Carlo study of Section 4 (replaces experiment_{1..12}_gpu.py).

Usage (from the repository root):
    python -m src.data_simulation.run_simulation --experiment 1 --trials 1000
    python -m src.data_simulation.run_simulation --experiment all --trials 1000 --workers 12

Experiments (a ladder from correct specification to strong misspecification)
    1  Cobb-Douglas, multiplicative homoskedastic error          (correctly specified)
    2  Cobb-Douglas, multiplicative heteroskedastic error        (OLS on logs biased)
    3  Cobb-Douglas, correlated inputs + 3 irrelevant inputs     (collinearity, selection)
    4  Translog                                                  (local misspecification)
    5  CES, sigma ~ U(0.2, 0.4), low noise + 2 irrelevant inputs (elasticities vary with x)
Experiments 4 and 5 also record the error of the local (per-observation) elasticities.
The former Experiment 5 (additive with interaction) is kept as dgp 'interactions'.
The 12 designs of the first revision (linear, factor, ARMA, AR) are in git history.

Each trial writes one row to results/simulation/experiment_<k>/trials.csv.
Re-running the command resumes from the trials already stored.
"""
import argparse
import math
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.functions.data_generator import DGPGenerator, elasticity_at_means, local_elasticities
from src.functions.feature_impact import (
    neural_iom_elasticities, fnn_elasticity_at_point, cosine, spearman,
    pairwise_rank_agreement, elasticity_mae)
from src.functions.neural_network_function import FlexibleNeuralNetwork
from src.functions.log_cobb_doulgas_neural_network_function import LogCobbDouglasNeuralNetwork

warnings.filterwarnings("ignore")

EXPERIMENTS = {
    1: ("cd_homo", False), 2: ("cd_hetero", False), 3: ("cd_corr", True),
    4: ("translog", False), 5: ("ces", True),
}
ACTIVATIONS = [nn.ReLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SELU, nn.Softplus]

ELASTICITY_METHODS = ["neural_iom", "ppml", "ols_loglog", "ols_levels", "fnn_elasticity",
                      "ig_signed"]
POSTHOC_METHODS = ["shap", "ig"]
METHODS = ELASTICITY_METHODS + POSTHOC_METHODS + ["random"]


# =============================================================================
# Configuration
# =============================================================================
DEFAULTS = dict(
    sample_size=10_000,
    n_candidates=3,           # random architectures per model and trial
    epochs=2000,
    patience=100,
    lr=1e-3,
    batch_size=None,          # full batch
    attribution_obs=1000,     # test observations used by post-hoc methods
    normalized=0,             # 0: unconstrained Neural IOM; 1: CRS (softmax)
)


# =============================================================================
# Data
# =============================================================================
def generate_with_mean(dgp, distract, n, rng):
    """Returns X, y, the conditional-mean function m(x) and the number of relevant inputs."""
    if dgp == "ces":
        X, y, mean_fn = DGPGenerator.ces(n, 4, rng, n_irrelevant=2)
        return X, y, mean_fn, 4
    if dgp == "interactions":
        # (former Experiment 5) m(x) = b1 x1 + b2 x2^2 + b3 x1 x2; x3, x4 irrelevant.
        X = DGPGenerator.lognormal_features(n, 4, rng)
        bb = rng.uniform(0.1, 1.0, size=3)
        mean_fn = lambda Z: bb[0] * Z[:, 0] + bb[1] * Z[:, 1] ** 2 + bb[2] * Z[:, 0] * Z[:, 1]
        y = mean_fn(X) + rng.normal(0, 0.1, size=n)
        return X, y, mean_fn, 2
    kw = dict(cd_homo={}, cd_hetero=dict(hetero=True),
              cd_corr=dict(n_irrelevant=3, rho=0.6), translog=dict(translog=True))[dgp]
    X, y, mean_fn, _ = DGPGenerator.multiplicative_cd(n, 4, rng, **kw)
    return X, y, mean_fn, 4


def generate(dgp, distract, n, rng):
    """Returns X, y, truth (elasticities at the means), number of relevant features."""
    X, y, mean_fn, p_rel = generate_with_mean(dgp, distract, n, rng)
    return X, y, elasticity_at_means(mean_fn, X), p_rel


LOCAL_OBS = 1000           # test observations used for the local-elasticity metric
LOCAL_EXPS = {4, 5}        # designs whose elasticities vary with x


def fnn_local_elasticities(model, X, device):
    """Autograd elasticities of a network (levels in, levels out) at every row of X."""
    x = torch.tensor(np.asarray(X, dtype=np.float32), device=device, requires_grad=True)
    model.eval()
    out = model(x)
    g, = torch.autograd.grad(out.sum(), x)
    return (g * x / out).detach().cpu().numpy()


def split(X, y, dgp, rng):
    """Random 64/16/20 split."""
    n = len(y)
    idx = rng.permutation(n)
    a, b = int(0.64 * n), int(0.80 * n)
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    f = lambda Z: Z.astype(np.float32)
    return (f(X[tr]), f(X[va]), f(X[te]),
            f(y[tr]).reshape(-1, 1), f(y[va]).reshape(-1, 1), f(y[te]).reshape(-1, 1))


# =============================================================================
# Models
# =============================================================================
def random_hidden(py_rng, p):
    n_layers = py_rng.randint(1, 4)
    max_neurons = min(32, 4 * p)
    return sorted([py_rng.randint(p, max_neurons) for _ in range(n_layers)], reverse=True)


def search_fnn(data, py_rng, cfg, device):
    p = data[0].shape[1]
    best = None
    for _ in range(cfg["n_candidates"]):
        hidden = random_hidden(py_rng, p)
        act = py_rng.choice(ACTIVATIONS)
        drop = py_rng.choice([0.0, 0.1, 0.2])
        net = FlexibleNeuralNetwork(*data, device=device)
        model, _, _, best_val, _, _, _ = net.train_model(
            hidden_layers=hidden, activation_fn=act, dropout_rate=drop,
            use_batchnorm=False, epochs=cfg["epochs"],
            early_stopping_patience=cfg["patience"],
            optimizer_kwargs={"lr": cfg["lr"]}, batch_size=cfg["batch_size"])
        if best is None or best_val < best[0]:
            best = (best_val, model, dict(hidden=hidden, act=act.__name__, dropout=drop))
    return best[1], best[2]


def search_iom(data, py_rng, cfg, device):
    p = data[0].shape[1]
    best = None
    for _ in range(cfg["n_candidates"]):
        hidden = random_hidden(py_rng, p)
        net = LogCobbDouglasNeuralNetwork(*data, device=device)
        model, _, _, best_val, _, _, _ = net.train_model(
            hidden_layers=hidden, dropout_rate=0.0, use_batchnorm=False,
            epochs=cfg["epochs"], early_stopping_patience=cfg["patience"],
            normalized=cfg["normalized"], optimizer_kwargs={"lr": cfg["lr"]},
            batch_size=cfg["batch_size"])
        if best is None or best_val < best[0]:
            best = (best_val, model, dict(hidden=hidden))
    return best[1], best[2]


def posthoc_importances(model, X_train, X_test, device, n_obs, seed):
    """Global importance = mean |attribution| over test observations (SHAP, IG), plus a
    signed, elasticity-scaled IG: zero baseline, no absolute value, mean attribution
    divided by the mean prediction.  For a linear f this equals beta_j xbar_j / f(xbar),
    i.e. the elasticity at the means."""
    from captum.attr import IntegratedGradients
    import shap

    g = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X_test[:n_obs]).to(device)
    Xb = torch.from_numpy(X_train[torch.randperm(len(X_train), generator=g)[:200].numpy()]).to(device)
    out = {}
    p = X_test.shape[1]
    torch.manual_seed(seed)
    try:
        a = IntegratedGradients(model).attribute(Xt, n_steps=50).detach().cpu().numpy()
        with torch.no_grad():
            fbar = float(model(Xt).mean())
        out["ig"] = np.abs(a).mean(axis=0)
        out["ig_signed"] = a.mean(axis=0) / fbar
    except Exception:
        out["ig"] = out["ig_signed"] = np.full(p, np.nan)
    try:
        expl = shap.GradientExplainer(model, Xb[:100])
        sv = expl.shap_values(Xt[:200])
        sv = sv[0] if isinstance(sv, list) else sv
        out["shap"] = np.abs(np.asarray(sv).reshape(Xt[:200].shape[0], -1)).mean(axis=0)
    except Exception:
        out["shap"] = np.full(p, np.nan)
    return out


def fit_ppml(X, y):
    """Poisson pseudo-maximum likelihood of y = exp(a + b' ln x) (Santos Silva-Tenreyro)."""
    import statsmodels.api as sm
    Z = sm.add_constant(np.log(X).astype(float))
    res = sm.GLM(np.clip(y.ravel().astype(float), 0, None), Z,
                 family=sm.families.Poisson()).fit(cov_type="HC1")
    return res


# =============================================================================
# One trial
# =============================================================================
def run_trial(experiment, trial, cfg, device_name="cpu"):
    dgp, distract = EXPERIMENTS[experiment]
    seed = 1_000_003 * experiment + trial
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    t0 = time.time()

    X, y, mean_fn, p_rel = generate_with_mean(dgp, distract, cfg["sample_size"], rng)
    truth = elasticity_at_means(mean_fn, X)
    data = split(X, y, dgp, rng)
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    x_bar = X.mean(axis=0)

    # ---- models ---------------------------------------------------------
    fnn, fnn_cfg = search_fnn(data, py_rng, cfg, device)
    iom, iom_cfg = search_iom(data, py_rng, cfg, device)

    ols = LinearRegression().fit(X_tr, y_tr)
    pos = y_tr.ravel() > 0
    ols_log = LinearRegression().fit(np.log(X_tr[pos]), np.log(y_tr[pos]))
    ppml = fit_ppml(X_tr, y_tr)

    # ---- prediction -----------------------------------------------------
    X_te_t = torch.from_numpy(X_te).to(device)
    with torch.no_grad():
        pred = {
            "fnn": fnn(X_te_t).cpu().numpy(),
            "neural_iom": iom(X_te_t).cpu().numpy(),
        }
    pred["ols_levels"] = ols.predict(X_te)
    pred["ols_loglog"] = np.exp(ols_log.predict(np.log(np.clip(X_te, 1e-6, None))))
    pred["ppml"] = ppml.predict(np.c_[np.ones(len(X_te)), np.log(X_te)])

    # ---- elasticities / importances -------------------------------------
    b = ols.coef_.ravel()
    est = {
        "neural_iom": neural_iom_elasticities(iom, cfg["normalized"]),
        "ols_levels": b * x_bar / float(ols.predict(x_bar[None, :]).ravel()[0]),
        "ols_loglog": ols_log.coef_.ravel(),
        "ppml": np.asarray(ppml.params)[1:],
        "fnn_elasticity": fnn_elasticity_at_point(fnn, x_bar),
    }
    est.update(posthoc_importances(fnn, X_tr, X_te, device, cfg["attribution_obs"], seed))
    est["random"] = rng.uniform(0, 1, size=X.shape[1])

    # ---- record -----------------------------------------------------------
    row = dict(experiment=experiment, trial=trial, seed=seed, dgp=dgp, distract=distract,
               p_total=X.shape[1], p_relevant=p_rel,
               fnn_hidden=str(fnn_cfg["hidden"]), fnn_activation=fnn_cfg["act"],
               fnn_dropout=fnn_cfg["dropout"], iom_hidden=str(iom_cfg["hidden"]),
               var_y_test=float(np.var(y_te)))
    for m, p in pred.items():
        row[f"mse_{m}"] = mean_squared_error(y_te, np.asarray(p).reshape(-1, 1))
        row[f"mae_{m}"] = mean_absolute_error(y_te, np.asarray(p).reshape(-1, 1))
    for m in METHODS:
        e = est[m]
        row[f"cosine_{m}"] = cosine(truth, e)
        row[f"spearman_{m}"] = spearman(truth, e)
        row[f"pairwise_{m}"] = pairwise_rank_agreement(truth, e)
        if m in ELASTICITY_METHODS:
            row[f"elast_mae_{m}"] = elasticity_mae(truth, e)
    if experiment in LOCAL_EXPS:
        Xl = X_te[:LOCAL_OBS].astype(float)
        E_true = local_elasticities(mean_fn, Xl)
        local = {m: np.broadcast_to(est[m], E_true.shape)
                 for m in ["neural_iom", "ppml", "ols_loglog"]}
        local["ols_levels"] = b[None, :] * Xl / ols.predict(Xl).reshape(-1, 1)
        local["fnn_elasticity"] = fnn_local_elasticities(fnn, X_te[:LOCAL_OBS], device)
        for m, E in local.items():
            row[f"local_mae_{m}"] = float(np.mean(np.abs(E - E_true)))
        row["local_sd_truth"] = float(E_true.std(axis=0).mean())
    row["truth"] = np.array2string(truth, precision=5, separator=",")
    row["est_neural_iom"] = np.array2string(est["neural_iom"], precision=5, separator=",")
    for m in ["fnn_elasticity", "ppml", "ols_loglog", "ig_signed"]:
        row[f"est_{m}"] = np.array2string(est[m], precision=5, separator=",")
    row["elapsed_s"] = time.time() - t0
    return row


# =============================================================================
# Driver
# =============================================================================
def out_path(experiment, tag):
    d = os.path.join(ROOT, "results", "simulation" + (f"_{tag}" if tag else ""),
                     f"experiment_{experiment}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "trials.csv")


def run_experiment(experiment, trials, cfg, tag="", device_name="cpu"):
    torch.set_num_threads(1)
    path = out_path(experiment, tag)
    done = set(pd.read_csv(path)["trial"]) if os.path.exists(path) else set()
    for t in range(trials):
        if t in done:
            continue
        row = run_trial(experiment, t, cfg, device_name)
        pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        print(f"[exp {experiment}] trial {t + 1}/{trials}  "
              f"mse fnn={row['mse_fnn']:.4f} iom={row['mse_neural_iom']:.4f} "
              f"var(y)={row['var_y_test']:.4f}  {row['elapsed_s']:.1f}s", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="all")
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="", help="suffix of the output folder")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=(int if isinstance(v, int) else float)
                        if v is not None else int, default=v)
    args = ap.parse_args()
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    exps = list(EXPERIMENTS) if args.experiment == "all" else \
        [int(e) for e in args.experiment.split(",")]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            futs = [ex.submit(run_experiment, e, args.trials, cfg, args.tag, args.device)
                    for e in exps]
            for f in futs:
                print("done:", f.result())
    else:
        for e in exps:
            run_experiment(e, args.trials, cfg, args.tag, args.device)


if __name__ == "__main__":
    main()
