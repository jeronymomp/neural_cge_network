"""
Aggregates results/simulation/experiment_*/trials.csv into summary CSVs and
LaTeX tables (written to results/simulation/tables/ and, optionally, injected
into Paper.tex between the markers
    % BEGIN AUTO simulation-tables   ...   % END AUTO simulation-tables

Usage:
    python -m src.data_simulation.summarize [--inject]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIM = os.path.join(ROOT, "results", "simulation")

LABEL = {"neural_iom": "Neural IOM", "neural_iom_conv": "Neural IOM, trained to convergence", "ppml": "PPML", "ols_loglog": "OLS (log-log)",
         "ols_levels": "OLS (levels)", "fnn_elasticity": "FNN elasticity (autograd)",
         "ig_signed": "IG, signed and scaled", "shap": "SHAP, mean $|\\cdot|$",
         "ig": "IG, mean $|\\cdot|$", "random": "Random", "fnn": "FNN"}
ELAST = ["neural_iom", "neural_iom_conv", "ppml", "ols_loglog", "ols_levels", "fnn_elasticity",
         "ig_signed"]
INTERP = [m for m in ELAST if m != "neural_iom_conv"] + ["shap", "ig", "random"]
LOCAL = ["neural_iom", "neural_iom_conv", "ppml", "ols_loglog", "ols_levels", "fnn_elasticity"]
LOCAL_EXPS = [4, 5]
POSTHOC_ABS = ["shap", "ig"]
PRED = ["neural_iom", "ppml", "fnn", "ols_loglog", "ols_levels"]
EXPS = [1, 2, 3, 4, 5]
HEAD = {1: "CD, homosk.", 2: "CD, heterosk.", 3: "CD, corr.\\ + irrel.", 4: "Translog",
        5: "CES + irrel."}


LOSS_EQ_LOCAL = ["local_mae_iom_mse", "local_mae_nls", "local_mae_iom_poisson", "local_mae_ppml"]


def read_loss_equivalence(path=None):
    """loss_equivalence.csv; rows of Experiments 4-5 carry four extra local-MAE columns."""
    path = path or os.path.join(SIM, "loss_equivalence.csv")
    head = open(path).readline().strip().split(",")
    names = head + [c for c in LOSS_EQ_LOCAL if c not in head]
    return pd.read_csv(path, names=names, skiprows=1).drop_duplicates(["experiment", "trial"])


def load(max_trials=None):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(SIM, "experiment_*", "trials.csv")))]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["experiment", "trial"])
    # Neural IOM trained to convergence (loss_equivalence.py: same seeds and training samples)
    le = os.path.join(SIM, "loss_equivalence.csv")
    if os.path.exists(le):
        c = read_loss_equivalence(le).rename(columns={
            "elast_mae_iom_mse": "elast_mae_neural_iom_conv",
            "local_mae_iom_mse": "local_mae_neural_iom_conv"})
        keep = [k for k in ["experiment", "trial", "elast_mae_neural_iom_conv",
                            "local_mae_neural_iom_conv"] if k in c.columns]
        df = df.merge(c[keep], on=["experiment", "trial"], how="left")
    if max_trials is not None:
        df = df[df.trial < max_trials]
    return df


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan, len(x)
    m = x.mean()
    h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return m, m - h, m + h, len(x)


def summary_frame(df):
    rows = []
    for e, g in df.groupby("experiment"):
        for col in g.columns:
            if re.match(r"^(cosine|spearman|pairwise|local_mae|elast_mae|mse|mae)_", col):
                metric, method = re.match(r"^(cosine|spearman|pairwise|local_mae|elast_mae|mse|mae)_(.+)$",
                                          col).groups()
                m, lo, hi, n = mean_ci(g[col])
                rows.append(dict(experiment=e, metric=metric, method=method,
                                 mean=m, ci_lower=lo, ci_upper=hi, n=n))
    return pd.DataFrame(rows)


def paired_frame(df):
    """Neural IOM minus each comparator, paired by trial."""
    rows = []
    for e, g in df.groupby("experiment"):
        for metric, comps in [("cosine", INTERP[1:]), ("spearman", INTERP[1:]),
                              ("pairwise", INTERP[1:]), ("elast_mae", ELAST[1:])]:
            pairs = [("neural_iom", c) for c in comps if c != "neural_iom_conv"]
            if metric == "elast_mae":
                pairs.append(("neural_iom_conv", "fnn_elasticity"))
            if metric == "elast_mae" and "local_mae_fnn_elasticity" in g.columns:
                pairs += [("neural_iom", "fnn_elasticity", "local_mae"),
                          ("neural_iom_conv", "fnn_elasticity", "local_mae")]
            for pr in pairs:
                base, c = pr[0], pr[1]
                met = pr[2] if len(pr) > 2 else metric
                if f"{met}_{c}" not in g.columns or f"{met}_{base}" not in g.columns:
                    continue
                d = (g[f"{met}_{base}"] - g[f"{met}_{c}"]).dropna().values
                m, lo, hi, n = mean_ci(d)
                p = stats.wilcoxon(d).pvalue if n > 10 and np.any(d != 0) else np.nan
                rows.append(dict(experiment=e, metric=met, base=base, comparator=c, mean_diff=m,
                                 ci_lower=lo, ci_upper=hi, n=n, wilcoxon_p=p))
    return pd.DataFrame(rows)


# =============================================================================
# LaTeX
# =============================================================================
def fmt(v, d=3):
    if pd.isna(v):
        return "--"
    out = f"{v:.{d}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out   # no "-0.000"


def _head(exps):
    return [" & " + " & ".join(rf"\textbf{{Exp. {e}}}" for e in exps) + r" \\",
            " & " + " & ".join(rf"{{\scriptsize {HEAD[e]}}}" for e in exps) + r" \\"]


def table(summ, metric, methods, exps, caption, label, lower_is_better=False, d=3, note=""):
    s = summ[summ.metric == metric].set_index(["experiment", "method"])
    out = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\resizebox{\textwidth}{!}{", rf"\begin{{tabular}}{{l{'c' * len(exps)}}}", r"\toprule"]
    h = _head(exps)
    out += [r"\textbf{Method}" + h[0], h[1], r"\midrule"]
    best = {}
    for e in exps:
        vals = {m: s.loc[(e, m), "mean"] for m in methods if (e, m) in s.index}
        vals = {k: v for k, v in vals.items() if not pd.isna(v) and k != "random"}
        if vals:
            best[e] = (min if lower_is_better else max)(vals, key=vals.get)
    for m in methods:
        cells, cis = [], []
        for e in exps:
            if (e, m) not in s.index:
                cells.append("--"); cis.append(""); continue
            r = s.loc[(e, m)]
            v = fmt(r["mean"], d)
            cells.append(rf"\textbf{{{v}}}" if best.get(e) == m else v)
            cis.append(f"({fmt(r['ci_lower'], d)}, {fmt(r['ci_upper'], d)})"
                       if not pd.isna(r["ci_lower"]) else "")
        out.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
        out.append(" & " + " & ".join(rf"{{\scriptsize {c}}}" for c in cis) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", "}"]
    if note:
        out.append(rf"\par\smallskip\noindent{{\scriptsize {note}}}")
    out += [r"\end{table}", ""]
    return "\n".join(out)


def paired_table(paired, exps, caption, label):
    sel = [("elast_mae", "ppml"), ("elast_mae", "ols_loglog"), ("elast_mae", "fnn_elasticity"),
           ("elast_mae", "ig_signed"), ("elast_mae", "fnn_elasticity", "neural_iom_conv"),
           ("local_mae", "fnn_elasticity"), ("local_mae", "fnn_elasticity", "neural_iom_conv"),
           ("spearman", "fnn_elasticity"), ("spearman", "best_posthoc"),
           ("pairwise", "best_posthoc")]
    mname = {"cosine": "Cosine", "spearman": "Spearman", "pairwise": "Pairwise agr.",
             "elast_mae": "Elasticity MAE", "local_mae": "Local elast.\\ MAE"}
    out = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\resizebox{\textwidth}{!}{", rf"\begin{{tabular}}{{ll{'c' * len(exps)}}}", r"\toprule"]
    h = _head(exps)
    out += [r"\textbf{Metric} & \textbf{Difference}" + h[0], " &" + h[1], r"\midrule"]
    for item in sel:
        metric, comp = item[0], item[1]
        base = item[2] if len(item) > 2 else "neural_iom"
        cells, cis = [], []
        for e in exps:
            p = paired[(paired.experiment == e) & (paired.metric == metric) & (paired.base == base)]
            if comp == "best_posthoc":
                cand = p[p.comparator.isin(POSTHOC_ABS)]
                r = cand.loc[cand.mean_diff.idxmin()] if len(cand) and cand.mean_diff.notna().any() else None
            else:
                q = p[p.comparator == comp]
                r = q.iloc[0] if len(q) else None
            if r is None or pd.isna(r["mean_diff"]):
                cells.append("--"); cis.append(""); continue
            star = "$^{*}$" if (r["ci_lower"] > 0 or r["ci_upper"] < 0) else ""
            cells.append(f"{r['mean_diff']:+.3f}{star}")
            extra = f" [{LABEL[r['comparator']].split(',')[0]}]" if comp == "best_posthoc" else ""
            cis.append(f"({r['ci_lower']:+.3f}, {r['ci_upper']:+.3f}){extra}")
        cname = "best post-hoc ($|\\cdot|$)" if comp == "best_posthoc" else LABEL[comp]
        bname = "IOM (conv.)" if base == "neural_iom_conv" else "IOM"
        out.append(f"{mname[metric]} & {bname} $-$ {cname} & " + " & ".join(cells) + r" \\")
        out.append(" & & " + " & ".join(rf"{{\scriptsize {c}}}" for c in cis) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", "}",
            r"\par\smallskip\noindent{\scriptsize Notes: paired by trial; 95\% CI in parentheses; "
            r"$^{*}$: the CI excludes zero. IOM: validation-selected Neural IOM; IOM (conv.): one "
            r"hidden layer trained to convergence (Table \ref{tab:loss_equivalence}). Local "
            r"elasticity MAE only for the designs whose elasticities vary with $x$. For the MAE "
            r"rows a negative difference favours the "
            r"Neural IOM; for Spearman and pairwise agreement a positive difference does.}",
            r"\end{table}", ""]
    return "\n".join(out)


def pred_table(summ, exps, caption, label):
    s = summ.set_index(["experiment", "metric", "method"])
    out = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\resizebox{\textwidth}{!}{", rf"\begin{{tabular}}{{l{'c' * len(exps)}}}", r"\toprule"]
    h = _head(exps)
    out += [r"\textbf{Model}" + h[0], h[1], r"\midrule"]
    for m in PRED:
        cells, cis = [], []
        for e in exps:
            if (e, "mse", m) not in s.index:
                cells.append("--"); cis.append(""); continue
            r = s.loc[(e, "mse", m)]
            cells.append(fmt(r["mean"], 4))
            cis.append(f"({fmt(r['ci_lower'], 4)}, {fmt(r['ci_upper'], 4)})")
        out.append(rf"{LABEL[m]} & " + " & ".join(cells) + r" \\")
        out.append(" & " + " & ".join(rf"{{\scriptsize {c}}}" for c in cis) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}", ""]
    return "\n".join(out)


NOTE_ABS = (r"Notes: means over trials, 95\% CI in parentheses; bold: best mean (Random excluded). "
            r"SHAP and IG with mean $|\cdot|$ are the standard global importances (unsigned, no "
            r"elasticity scale); ``IG, signed and scaled'' uses a zero baseline, no absolute value, "
            r"and divides the mean attribution by the mean prediction.")


def build_main(summ):
    """Tables shown in the body of the paper."""
    return "\n".join([
        table(summ, "elast_mae", ELAST, EXPS,
              r"Mean Absolute Error of the Estimated Elasticities (95\% CI)",
              "tab:elast_mae", lower_is_better=True,
              note=r"Notes: means over trials; bold: most accurate. Only methods that deliver "
                   r"signed elasticities are included. Neural IOM: validation-selected architecture "
                   r"with early stopping; trained to convergence: one hidden layer, no early "
                   r"stopping, same training sample."),
        table(summ, "local_mae", LOCAL, LOCAL_EXPS,
              r"Mean Absolute Error of the Local Elasticities (95\% CI)",
              "tab:local_mae", lower_is_better=True,
              note=r"Notes: error of the elasticity at each of 1,000 test observations, averaged "
                   r"over observations, inputs and trials. Constant-elasticity estimators use the "
                   r"same value at every observation; the FNN elasticity is computed by "
                   r"automatic differentiation at each observation."),
        table(summ, "spearman", INTERP, EXPS,
              r"Spearman Rank Correlation with the True Elasticities (95\% CI)",
              "tab:spearman", note=NOTE_ABS),
    ])


def build_tables(summ, paired):
    """Appendix tables."""
    return "\n".join([
        paired_table(paired, EXPS, r"Paired Differences, Neural IOM minus Comparator (95\% CI)",
                     "tab:paired"),
        table(summ, "cosine", INTERP, EXPS,
              r"Cosine Similarity with the True Elasticities (95\% CI)", "tab:cosine",
              note=NOTE_ABS),
        table(summ, "pairwise", INTERP, EXPS,
              r"Pairwise Rank Agreement with the True Elasticities (95\% CI)", "tab:pairwise",
              note=NOTE_ABS),
        pred_table(summ, EXPS, r"Out-of-Sample Mean Squared Error (95\% CI)", "tab:prediction"),
    ])


def inject(tex_block, marker):
    path = os.path.join(ROOT, "Paper.tex")
    s = open(path, encoding="utf-8").read()
    begin, end = f"% BEGIN AUTO {marker}", f"% END AUTO {marker}"
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if not pat.search(s):
        raise SystemExit(f"markers for {marker} not found in Paper.tex")
    s = pat.sub(lambda _: f"{begin}\n{tex_block}\n{end}", s)
    open(path, "w", encoding="utf-8").write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    ap.add_argument("--max-trials", type=int, default=100000,
                    help="use trials 0..max_trials-1 of every experiment")
    args = ap.parse_args()
    df = load(args.max_trials)
    out = os.path.join(SIM, "tables")
    os.makedirs(out, exist_ok=True)
    summ = summary_frame(df)
    paired = paired_frame(df)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    paired.to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    df.groupby("experiment").agg(trials=("trial", "count"),
                                 p_mean=("p_total", "mean"),
                                 var_y=("var_y_test", "mean"),
                                 minutes=("elapsed_s", lambda x: x.sum() / 60)).to_csv(
        os.path.join(out, "trials_overview.csv"))
    tex = build_tables(summ, paired)
    main_tex = build_main(summ)
    open(os.path.join(out, "simulation_tables.tex"), "w").write(tex)
    open(os.path.join(out, "simulation_main_tables.tex"), "w").write(main_tex)
    if args.inject:
        inject(tex, "simulation-tables")
        inject(main_tex, "simulation-main")
    print(df.groupby("experiment").trial.count().to_dict())


if __name__ == "__main__":
    main()
