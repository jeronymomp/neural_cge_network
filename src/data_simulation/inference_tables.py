"""
LaTeX tables for the coverage study (bootstrap_coverage.py), the loss-equivalence check
(loss_equivalence.py) and the PWT labour-share validation; with --inject they are written
into Paper.tex between the markers 'inference-tables' and 'pwt-table'.

Usage: python -m src.data_simulation.inference_tables [--inject]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.data_simulation.summarize import inject, read_loss_equivalence  # noqa: E402

LAB = {"neural_iom_percentile": "Neural IOM, bootstrap percentile",
       "neural_iom_normal": "Neural IOM, bootstrap s.e.",
       "ppml_hc1": "PPML, HC1 s.e.", "ols_loglog_hc1": "OLS (log-log), HC1 s.e."}


def coverage_table():
    files = glob.glob(os.path.join(ROOT, "results", "bootstrap", "coverage_exp*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["abs_err"] = (d.est - d.truth).abs()
    g = d.groupby(["method", "experiment"]).agg(cov=("covered", "mean"), width=("width", "mean"),
                                                 err=("abs_err", "mean"), n=("trial", "nunique"))
    exps = sorted(d.experiment.unique())
    ntr = int(g.n.min())
    out = [r"\begin{table}[H]", r"\centering",
           rf"\caption{{Coverage of 95\% Confidence Intervals for the Elasticities ($n=1{{,}}000$, "
           rf"{ntr} trials $\times$ 4 elasticities)}}",
           r"\label{tab:coverage}", r"\begin{tabular}{l" + "ccc" * len(exps) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{Exp. {e}}}}}" for e in exps) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(exps))),
           r"\textbf{Interval} & " + " & ".join(r"Coverage & Width & MAE" for _ in exps) + r" \\",
           r"\midrule"]
    for m in LAB:
        cells = []
        for e in exps:
            r = g.loc[(m, e)]
            cells += [f"{r['cov']:.2f}", f"{r['width']:.3f}", f"{r['err']:.3f}"]
        out.append(f"{LAB[m]} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\par\smallskip\noindent{\scriptsize Notes: share of intervals that contain the true "
            r"elasticity, mean interval width and mean absolute error of the point estimate. "
            r"Exp.~1: Cobb--Douglas with homoskedastic multiplicative error; Exp.~2: heteroskedastic. "
            r"Neural IOM: one hidden layer with $p$ units, least squares in levels, trained to "
            r"convergence; 100 bootstrap resamples per trial.}",
            r"\end{table}", ""]
    return "\n".join(out), g


def loss_table():
    d = read_loss_equivalence()
    exps = sorted(d.experiment.unique())
    rows = [("Max.\\ $|$Neural IOM (squared error) $-$ NLS$|$", "maxdiff_iom_mse_vs_nls", "max"),
            ("Max.\\ $|$Neural IOM (Poisson deviance) $-$ PPML$|$", "maxdiff_iom_poisson_vs_ppml", "max"),
            ("Elasticity MAE, Neural IOM (squared error)", "elast_mae_iom_mse", "mean"),
            ("Elasticity MAE, Neural IOM (Poisson deviance)", "elast_mae_iom_poisson", "mean")]
    out = [r"\begin{table}[H]", r"\centering",
           rf"\caption{{The Loss Determines the Estimator: Neural IOM Trained to Convergence "
           rf"({d.groupby('experiment').trial.count().min()} trials per experiment)}}",
           r"\label{tab:loss_equivalence}", r"\resizebox{\textwidth}{!}{",
           r"\begin{tabular}{l" + "c" * len(exps) + "}", r"\toprule",
           r" & " + " & ".join(rf"\textbf{{Exp. {e}}}" for e in exps) + r" \\", r"\midrule"]
    for lab, col, how in rows:
        v = d.groupby("experiment")[col].agg(how)
        fmtv = (lambda x: f"{x:.1e}") if how == "max" else (lambda x: f"{x:.3f}")
        out.append(f"{lab} & " + " & ".join(fmtv(v[e]) for e in exps) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", "}",
            r"\par\smallskip\noindent{\scriptsize Notes: same training samples as in Table "
            r"\ref{tab:elast_mae}. First two rows: largest absolute difference between elasticities "
            r"over all trials and inputs. NLS computed with Levenberg--Marquardt, PPML with a "
            r"Poisson GLM.}",
            r"\end{table}", ""]
    return "\n".join(out), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    args = ap.parse_args()
    parts = []
    t, g = coverage_table()
    parts.append(t)
    print(g.round(3))
    t, d = loss_table()
    parts.append(t)
    print(d.groupby("experiment").agg(["mean", "max"]).round(4).T)
    tex = "\n".join(parts)
    out = os.path.join(ROOT, "results", "simulation", "tables", "inference_tables.tex")
    open(out, "w").write(tex)
    pwt = os.path.join(ROOT, "results", "pwt", "labour_share_table.tex")
    if args.inject:
        inject(tex, "inference-tables")
        if os.path.exists(pwt):
            inject(open(pwt).read(), "pwt-table")


if __name__ == "__main__":
    main()
