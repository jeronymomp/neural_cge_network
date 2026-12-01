"""
Builds the LaTeX tables of the Solow application from results/solow/<spec>/ and,
with --inject, writes them into Paper.tex between
    % BEGIN AUTO solow-tables   ...   % END AUTO solow-tables

Usage:  python -m src.empirical_application.Solow.make_tables [--inject]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.data_simulation.summarize import inject, mean_ci  # noqa: E402

VARS = {"textbook": ["s", "n"], "augmented": ["s", "n", "hc"]}
VLAB = {"s": r"$\ln(I/Y)$", "n": r"$\ln(n+g+\delta)$", "hc": r"$\ln(\text{School})$"}
MRW = {"textbook": {"s": 1.42, "n": -1.97}, "augmented": {"s": 0.69, "n": -1.73, "hc": 0.66}}
POST = [("shap", "SHAP"), ("ig", "IG"), ("dl", "DL"), ("gs", "GS"), ("fa", "FA"), ("nt", "NT")]


def cell(x, d=2):
    m, lo, hi, _ = mean_ci(x)
    return f"{m:.{d}f}", f"({lo:.{d}f}, {hi:.{d}f})"


def spec_table(spec):
    d = os.path.join(ROOT, "results", "solow", spec)
    runs = pd.read_csv(os.path.join(d, "runs.csv"))
    full = pd.read_csv(os.path.join(d, "ols_full_sample.csv"), index_col=0)
    sample = pd.read_csv(os.path.join(d, "sample.csv"))
    vs = VARS[spec]
    nc = len(vs)
    cols = "l" + "c" * nc + "cccc"
    head = " & ".join(rf"\textbf{{{VLAB[v]}}}" for v in vs)
    out = [r"\begin{table}[H]", r"\centering",
           rf"\caption{{{spec.capitalize()} Solow Model: Elasticities and Fit "
           rf"(mean over {len(runs)} splits, 95\% CI in parentheses)}}",
           rf"\label{{tab:solow_{spec}_results}}",
           r"\resizebox{\textwidth}{!}{", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
           rf"\textbf{{Method}} & {head} & \textbf{{Cosine}} & \textbf{{Same signs}} & "
           r"\textbf{R$^2$ (full)} & \textbf{MSE (test)} \\", r"\midrule"]

    # reference rows
    out.append(r"\multicolumn{" + str(nc + 5) + r"}{l}{\textit{Reference estimates}} \\")
    mrw = " & ".join(f"{MRW[spec][v]:.2f}" for v in vs)
    out.append(rf"MRW (1992), published & {mrw} & -- & -- & -- & -- \\")
    fo = " & ".join(f"{full.loc[v, 'coef']:.2f}" for v in vs)
    fse = " & ".join(rf"{{\scriptsize [{full.loc[v, 'se_hc1']:.2f}]}}" for v in vs)
    out.append(rf"OLS, full sample (N={int(sample.n_countries[0])}) & {fo} & -- & -- & "
               rf"{sample.r2_full_ols[0]:.2f} & -- \\")
    out.append(rf" & {fse} & & & & \\")

    out.append(r"\midrule")
    out.append(r"\multicolumn{" + str(nc + 5) + r"}{l}{\textit{Estimated on each training split "
               r"(elasticities, signed)}} \\")
    for key, lab, pred in [("ols", "OLS (log-log)", "ols"), ("neural_iom", "Neural IOM", "neural_iom"),
                           ("fnn_elasticity", "FNN average elasticity", "fnn")]:
        if f"coef_{key}_{vs[0]}" not in runs.columns:
            continue
        c = [cell(runs[f"coef_{key}_{v}"]) for v in vs]
        cos = cell(runs[f"cosine_{key}"])
        sg = f"{runs[f'signs_{key}'].mean():.2f}"
        r2 = cell(runs[f"r2_full_{pred}"])
        mse = cell(runs[f"mse_test_{pred}"])
        out.append(f"{lab} & " + " & ".join(x[0] for x in c) +
                   f" & {cos[0]} & {sg} & {r2[0]} & {mse[0]} \\\\")
        out.append(" & " + " & ".join(rf"{{\scriptsize {x[1]}}}" for x in c) +
                   rf" & {{\scriptsize {cos[1]}}} & & {{\scriptsize {r2[1]}}} & {{\scriptsize {mse[1]}}} \\")

    conv_path = os.path.join(d, "converged.csv")
    if os.path.exists(conv_path):
        conv = pd.read_csv(conv_path)
        c = [cell(conv[f"coef_{v}"]) for v in vs]
        cos = cell(conv["cosine"])
        out.append("Neural IOM, trained to convergence & " + " & ".join(x[0] for x in c) +
                   f" & {cos[0]} & -- & -- & -- \\\\")
        out.append(" & " + " & ".join(rf"{{\scriptsize {x[1]}}}" for x in c) +
                   rf" & {{\scriptsize {cos[1]}}} & & & \\")
    out.append(r"\midrule")
    out.append(r"\multicolumn{" + str(nc + 5) + r"}{l}{\textit{Post-hoc attributions of the FNN "
               r"(mean $|$attribution$|$, unsigned; cosine computed against $|\hat\beta_{OLS}|$)}} \\")
    for key, lab in POST:
        c = [cell(runs[f"imp_{key}_{v}"]) for v in vs]
        cos = cell(runs[f"cosine_abs_{key}"])
        out.append(f"{lab} & " + " & ".join(x[0] for x in c) + f" & {cos[0]} & -- & -- & -- \\\\")
        out.append(" & " + " & ".join(rf"{{\scriptsize {x[1]}}}" for x in c) +
                   rf" & {{\scriptsize {cos[1]}}} & & & \\")
    out += [r"\bottomrule", r"\end{tabular}", "}",
            r"\par\smallskip\noindent{\scriptsize Notes: dependent variable is the 1971--2019 mean of "
            r"$\ln(Y/L)$. HC1 standard errors in brackets. ``Cosine'' is the cosine similarity with "
            r"the OLS elasticities estimated on the same training split; ``Same signs'' is the share "
            r"of splits in which all signs coincide with that OLS. ``Trained to convergence'': one hidden layer, no early stopping, 10{,}000 epochs on the same training split. R$^2$ is computed on the full "
            r"sample and MSE on the 15\% test split, both for $\ln(Y/L)$.}",
            r"\end{table}", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    args = ap.parse_args()
    tex = "\n".join(spec_table(s) for s in ["textbook", "augmented"])
    out = os.path.join(ROOT, "results", "solow", "solow_tables.tex")
    open(out, "w").write(tex)
    if args.inject:
        inject(tex, "solow-tables")
    print(tex[:1500])


if __name__ == "__main__":
    main()
