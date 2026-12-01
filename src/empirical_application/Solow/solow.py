"""
Solow application of Section 5 (replaces empirical_application_{1,2,2_1,2_2,2_3,3}.py).

Usage (from the repository root):
    python -m src.empirical_application.Solow.solow --spec textbook  --seeds 20
    python -m src.empirical_application.Solow.solow --spec augmented --seeds 20

Data (Penn World Table, src/empirical_application/pwt_data.xlsx), one row per country:
    ln_y  : mean over 1971-2019 of ln(rgdpna / pop)
    s     : mean of csh_i (investment share of GDP) over 1960-1985
    n     : average log growth of pop over 1960-1985; the regressor is n + g + delta
    hc    : mean of the PWT human-capital index over 1971-2019 (augmented spec only)

Protocol, repeated for each seed (different 70/15/15 split and initialisation):
    * OLS of ln_y on ln(s), ln(n+g+delta) [, ln(hc)]  fitted on the training split
      -> benchmark elasticities ("local OLS")
    * Neural IOM (inputs in levels, loss on ln y) -> elasticities = row of A^(L)...A^(1)
    * FNN on logs -> average elasticity d ln y / d ln x_j (autograd) and post-hoc
      attributions (mean |attribution|, compared with |OLS| because they carry no sign)
    * architectures of both networks chosen on the validation split
Outputs go to results/solow/<spec>/ and Figures/.
"""
import argparse
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from src.functions.feature_impact import (neural_iom_elasticities, fnn_average_elasticity,
                                          cosine, spearman)
from src.functions.neural_network_function import FlexibleNeuralNetwork
from src.functions.cd_mixture import CDMixtureNet
from src.functions.training import fit
from src.functions.log_cobb_doulgas_neural_network_function import (
    LogCobbDouglasNeuralNetwork, LogSpaceMSELoss)

warnings.filterwarnings("ignore")

G, DELTA = 0.02, 0.03
MRW = {"textbook": {"s": 1.42, "n": -1.97},
       "augmented": {"s": 0.69, "n": -1.73, "hc": 0.66}}
CFG = dict(n_candidates=10,
           fnn_epochs=5000, fnn_patience=300, fnn_lr=1e-3,
           iom_epochs=20000, iom_patience=1000, iom_lr=2e-2,
           weight_decay=1e-4,
           ces_epochs=5000, ces_patience=300, ces_lr=1e-2)


# =============================================================================
# Data
# =============================================================================
def load_data(spec):
    pwt = pd.read_excel(os.path.join(ROOT, "src", "empirical_application", "pwt_data.xlsx"))
    early = pwt[(pwt.year >= 1960) & (pwt.year <= 1985)]
    late = pwt[(pwt.year >= 1971) & (pwt.year <= 2019)].copy()
    late["ln_y"] = np.log(late.rgdpna / late["pop"])

    pop = early.dropna(subset=["pop"]).sort_values("year").groupby("countrycode")["pop"]
    years = early.dropna(subset=["pop"]).sort_values("year").groupby("countrycode")["year"]
    n = (np.log(pop.last()) - np.log(pop.first())) / (years.last() - years.first())

    df = pd.DataFrame({
        "ln_y": late.groupby("countrycode")["ln_y"].mean(),
        "s": early.groupby("countrycode")["csh_i"].mean(),
        "n": n + G + DELTA,
    })
    cols = ["s", "n"]
    if spec == "augmented":
        df["hc"] = late.groupby("countrycode")["hc"].mean()
        cols.append("hc")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df[cols] > 0).all(axis=1)]
    return df, cols


# =============================================================================
# Models
# =============================================================================
def fit_fnn(data, py_rng, device):
    p = data[0].shape[1]
    best = None
    for _ in range(CFG["n_candidates"]):
        hidden = sorted([py_rng.randint(p, min(16, 4 * p)) for _ in range(py_rng.randint(1, 3))],
                        reverse=True)
        act = py_rng.choice([nn.ReLU, nn.Tanh, nn.GELU, nn.ELU, nn.Softplus])
        drop = py_rng.choice([0.0, 0.1])
        m, _, _, val, _, _, _ = FlexibleNeuralNetwork(*data, device=device).train_model(
            hidden_layers=hidden, activation_fn=act, dropout_rate=drop,
            epochs=CFG["fnn_epochs"], early_stopping_patience=CFG["fnn_patience"],
            optimizer_kwargs={"lr": CFG["fnn_lr"], "weight_decay": CFG["weight_decay"]})
        if best is None or val < best[0]:
            best = (val, m, f"{hidden}/{act.__name__}/{drop}")
    return best[1], best[2]


def fit_iom(data, py_rng, device):
    p = data[0].shape[1]
    best = None
    for _ in range(CFG["n_candidates"]):
        hidden = sorted([py_rng.randint(p, min(8, 4 * p)) for _ in range(py_rng.randint(1, 2))],
                        reverse=True)
        m, _, _, val, _, _, _ = LogCobbDouglasNeuralNetwork(*data, device=device).train_model(
            hidden_layers=hidden, loss_fn=LogSpaceMSELoss, normalized=0,
            epochs=CFG["iom_epochs"], early_stopping_patience=CFG["iom_patience"],
            optimizer_kwargs={"lr": CFG["iom_lr"]})
        if best is None or val < best[0]:
            best = (val, m, str(hidden))
    return best[1], best[2]


class _LogOut(nn.Module):
    """Wraps a CDMixtureNet so that it returns ln y."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, Z):
        return self.net.log_forward(Z)


def fit_ces(data, py_rng):
    """CES-node network (CES aggregation of Cobb-Douglas technologies), inputs in levels,
    squared-error loss on ln y.  Exponents are UNRESTRICTED in sign (crs=False), because the
    Solow regression has a negative elasticity for n+g+delta; aggregation weights w >= 0 and
    rho < 1 are learned.  Architecture chosen on the validation split among n_candidates
    random configurations; every candidate is trained from both signs of rho (rho = 0.31 and
    rho = -2.05), since gradient descent does not cross rho = 0."""
    Xtr, Xva, _, ytr, yva, _ = (torch.from_numpy(a) for a in data)
    p = Xtr.shape[1]
    best = None
    for _ in range(CFG["n_candidates"]):
        hidden = () if py_rng.random() < 0.5 else (py_rng.randint(p, min(8, 4 * p)),)
        n_tech = py_rng.randint(4, 8)
        for rho_raw in (0.0, 3.0):
            net = CDMixtureNet(p, hidden=hidden, n_tech=n_tech, crs=False,
                               x_scale=Xtr.max(0).values, ces_aggregation=True)
            with torch.no_grad():
                for layer in net.layers:
                    layer.rho_raw.fill_(rho_raw)
            w = _LogOut(net)
            opt = torch.optim.Adam(net.parameters(), lr=CFG["ces_lr"])
            _, _, val = fit(w, nn.MSELoss(), opt, Xtr, ytr, Xva, yva, epochs=CFG["ces_epochs"],
                            early_stopping_patience=CFG["ces_patience"])
            if best is None or val < best[0]:
                best = (val, w, f"{list(hidden)}/K={n_tech}/rho0={'+' if rho_raw == 0 else '-'}")
    return best[1], best[2]


def posthoc(model, X_train, X_all):
    from captum.attr import (IntegratedGradients, DeepLift, GradientShap,
                             NoiseTunnel, FeatureAblation)
    Xt = torch.from_numpy(X_all)
    Xb = torch.from_numpy(X_train)
    ig = IntegratedGradients(model)
    out = {}
    for name, fn in {
        "ig": lambda: ig.attribute(Xt, n_steps=50),
        "dl": lambda: DeepLift(model).attribute(Xt),
        "gs": lambda: GradientShap(model).attribute(Xt, baselines=Xb, n_samples=20),
        "fa": lambda: FeatureAblation(model).attribute(Xt),
        "nt": lambda: NoiseTunnel(ig).attribute(Xt, nt_type="smoothgrad", nt_samples=10, n_steps=20),
    }.items():
        try:
            out[name] = fn().detach().abs().mean(0).numpy()
        except Exception:
            out[name] = np.full(X_all.shape[1], np.nan)
    try:
        import shap
        sv = shap.GradientExplainer(model, Xb).shap_values(Xt)
        sv = np.asarray(sv[0] if isinstance(sv, list) else sv).reshape(len(Xt), -1)
        out["shap"] = np.abs(sv).mean(0)
    except Exception:
        out["shap"] = np.full(X_all.shape[1], np.nan)
    return out


# =============================================================================
# One seed
# =============================================================================
def run_seed(df, cols, seed, device):
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    torch.manual_seed(seed)

    X_lvl = df[cols].values.astype(np.float32)
    X_log = np.log(X_lvl)
    y = df["ln_y"].values.reshape(-1, 1).astype(np.float32)
    idx = rng.permutation(len(df))
    a, b = int(0.70 * len(df)), int(0.85 * len(df))
    tr, va, te = idx[:a], idx[a:b], idx[b:]

    ols = LinearRegression().fit(X_log[tr], y[tr])
    beta = ols.coef_.ravel()

    fnn, fnn_arch = fit_fnn((X_log[tr], X_log[va], X_log[te], y[tr], y[va], y[te]), py_rng, device)
    iom, iom_arch = fit_iom((X_lvl[tr], X_lvl[va], X_lvl[te], y[tr], y[va], y[te]), py_rng, device)
    ces, ces_arch = fit_ces((X_lvl[tr], X_lvl[va], X_lvl[te], y[tr], y[va], y[te]), py_rng)

    with torch.no_grad():
        pred_fnn = fnn(torch.from_numpy(X_log)).numpy()
        pred_iom = np.log(np.clip(iom(torch.from_numpy(X_lvl)).numpy(), 1e-6, None))
        pred_ces = ces(torch.from_numpy(X_lvl)).numpy()
        E_ces = ces.net.local_elasticity(torch.from_numpy(X_lvl)).numpy()   # (N, p), exact
    pred_ols = ols.predict(X_log)

    est = {"ols": beta,
           "neural_iom": neural_iom_elasticities(iom, 0),
           "fnn_elasticity": fnn_average_elasticity(fnn, X_log, log_inputs=True, log_output=True),
           "cdmix_ces": E_ces.mean(axis=0)}
    ph = posthoc(fnn, X_log[tr], X_log)

    row = dict(seed=seed, n_train=len(tr), n_valid=len(va), n_test=len(te),
               fnn_arch=fnn_arch, iom_arch=iom_arch, ces_arch=ces_arch,
               ces_rho=str([round(float(1 - torch.nn.functional.softplus(l.rho_raw)[0]), 3)
                            for l in ces.net.layers]))
    for c, sd in zip(cols, E_ces.std(axis=0)):
        row[f"sd_cdmix_ces_{c}"] = sd          # dispersion of the local elasticity across countries
    for name, p in [("ols", pred_ols), ("neural_iom", pred_iom), ("fnn", pred_fnn),
                    ("cdmix_ces", pred_ces)]:
        row[f"r2_full_{name}"] = r2_score(y, p)
        row[f"mse_test_{name}"] = mean_squared_error(y[te], p[te])
        row[f"mse_full_{name}"] = mean_squared_error(y, p)
    for m, e in est.items():
        for c, v in zip(cols, e):
            row[f"coef_{m}_{c}"] = v
        row[f"cosine_{m}"] = cosine(beta, e)
        row[f"signs_{m}"] = float(np.all(np.sign(e) == np.sign(beta)))
        row[f"maxabsdiff_{m}"] = float(np.max(np.abs(e - beta)))
    for m, e in ph.items():
        for c, v in zip(cols, e):
            row[f"imp_{m}_{c}"] = v
        row[f"cosine_abs_{m}"] = cosine(np.abs(beta), e)
        row[f"spearman_abs_{m}"] = spearman(np.abs(beta), e)
    return row, (ols, iom, fnn, ces)


# =============================================================================
# Comparative statics
# =============================================================================
def comparative_statics(df, cols, models, spec, out_png):
    ols, iom, fnn, ces = models
    shocks = np.linspace(-0.2, 0.2, 9)
    x_lvl = df[cols].values.mean(axis=0).astype(np.float32)   # base point: sample means (levels)
    x_log = np.log(x_lvl)
    resp = {"OLS": [], "Neural IOM": [], "FNN": [], "CES-node network": []}
    with torch.no_grad():
        base_iom = np.log(iom(torch.from_numpy(x_lvl[None])).item())
        base_fnn = fnn(torch.from_numpy(x_log[None])).item()
        base_ces = ces(torch.from_numpy(x_lvl[None])).item()
    base_ols = ols.predict(x_log[None]).item()
    for s in shocks:
        xl = x_lvl.copy(); xl[0] *= np.exp(s)
        xg = x_log.copy(); xg[0] += s
        with torch.no_grad():
            resp["Neural IOM"].append(np.log(iom(torch.from_numpy(xl[None])).item()) - base_iom)
            resp["FNN"].append(fnn(torch.from_numpy(xg[None])).item() - base_fnn)
            resp["CES-node network"].append(ces(torch.from_numpy(xl[None])).item() - base_ces)
        resp["OLS"].append(ols.predict(xg[None]).item() - base_ols)
    plt.figure(figsize=(5.5, 4))
    for (k, v), mk, ls in zip(resp.items(), ["s", "o", "^", "D"], ["-", "--", ":", "-."]):
        plt.plot(shocks, v, marker=mk, linestyle=ls, label=k)
    plt.axhline(0, color="grey", lw=0.8)
    plt.xlabel(r"Shock to $\ln(I/Y)$")
    plt.ylabel(r"Change in predicted $\ln(Y/L)$")
    plt.title(f"{spec.capitalize()} Solow: response to investment shocks")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    return pd.DataFrame({"shock": shocks, **resp})


# =============================================================================
# Driver
# =============================================================================
def summarise(df_runs, cols):
    def ci(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        m = x.mean()
        h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1) if len(x) > 1 else np.nan
        return m, m - h, m + h
    rows = []
    for c in df_runs.columns:
        if df_runs[c].dtype.kind in "fi" and c != "seed":
            m, lo, hi = ci(df_runs[c])
            rows.append(dict(metric=c, mean=m, ci_lower=lo, ci_upper=hi))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=["textbook", "augmented"], required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    out_dir = os.path.join(ROOT, "results", "solow", args.spec)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "Figures"), exist_ok=True)

    df, cols = load_data(args.spec)
    print(f"[{args.spec}] countries: {len(df)}")

    # Full-sample OLS with HC1 standard errors (reported as the benchmark regression)
    Xc = sm.add_constant(np.log(df[cols]))
    full = sm.OLS(df["ln_y"], Xc).fit(cov_type="HC1")
    with open(os.path.join(out_dir, "ols_full_sample.txt"), "w") as fh:
        fh.write(full.summary().as_text())
    pd.DataFrame({"coef": full.params, "se_hc1": full.bse, "pvalue": full.pvalues}).to_csv(
        os.path.join(out_dir, "ols_full_sample.csv"))
    print(full.params.round(3).to_dict(), "R2", round(full.rsquared, 3))

    rows, first_models = [], None
    for s in range(args.seeds):
        row, models = run_seed(df, cols, s, device)
        rows.append(row)
        if first_models is None:
            first_models = models
        print(f"[{args.spec}] seed {s}: OLS {[round(row[f'coef_ols_{c}'], 3) for c in cols]}  "
              f"IOM {[round(row[f'coef_neural_iom_{c}'], 3) for c in cols]}  "
              f"FNN-el {[round(row[f'coef_fnn_elasticity_{c}'], 3) for c in cols]}  "
              f"CES {[round(row[f'coef_cdmix_ces_{c}'], 3) for c in cols]} rho={row['ces_rho']}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    summarise(runs, cols).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    pd.DataFrame({"n_countries": [len(df)], "r2_full_ols": [full.rsquared]}).to_csv(
        os.path.join(out_dir, "sample.csv"), index=False)

    cs = comparative_statics(df, cols, first_models, args.spec,
                             os.path.join(out_dir, f"comparative_statics_{args.spec}.png"))
    cs.to_csv(os.path.join(out_dir, "comparative_statics.csv"), index=False)


if __name__ == "__main__":
    main()
