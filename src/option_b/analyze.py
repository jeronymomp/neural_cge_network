"""Summarises results/option_b/*.csv (means and 95% CIs; paired comparison of cdmix_crs vs others)."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", "option_b", "*.csv"))
                if not f.endswith("summary.csv") and not f.endswith("paired.csv")])
pd.set_option("display.width", 220)

order = [m for m in ["ols_loglog", "translog", "fnn", "snn_celu", "cdmix_free", "cdmix_crs", "cdmix_ces"]
         if m in set(df.method)]
base = "cdmix_ces" if "cdmix_ces" in order else "cdmix_crs"
summ = df.groupby(["dgp", "n", "method"])[
    ["elast_mae_in", "elast_mae_out", "rmse_in", "neg_elast_share_in", "neg_elast_share_out", "seconds"]
].mean().reset_index()
summ.to_csv(os.path.join(ROOT, "results", "option_b", "summary.csv"), index=False)
for metric in ["elast_mae_in", "elast_mae_out", "rmse_in", "neg_elast_share_out"]:
    print(f"\n== {metric}")
    t = summ.pivot_table(index=["dgp", "n"], columns="method", values=metric)[order]
    print(t.round(4).to_string())

rows = []
w = df.pivot_table(index=["dgp", "n", "rep"], columns="method", values=["elast_mae_in", "elast_mae_out"])
for metric in ["elast_mae_in", "elast_mae_out"]:
    for comp in [c for c in ["translog", "fnn", "snn_celu", "cdmix_crs"] if c != base and c in order]:
        d = (w[(metric, base)] - w[(metric, comp)]).groupby(level=[0, 1])
        for (g, n), x in d:
            x = x.dropna().values
            h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
            rows.append(dict(metric=metric, comparator=comp, dgp=g, n=n, mean_diff=x.mean(),
                             lo=x.mean() - h, hi=x.mean() + h, share_cdmix_better=(x < 0).mean()))
paired = pd.DataFrame(rows)
paired.to_csv(os.path.join(ROOT, "results", "option_b", "paired.csv"), index=False)
print(f"\n== paired: {base} minus comparator (negative = {base} better)")
paired["sig"] = np.where(paired.hi < 0, "better", np.where(paired.lo > 0, "worse", "n.s."))
print(paired.pivot_table(index=["metric", "dgp", "n"], columns="comparator", values="sig", aggfunc="first").to_string())
