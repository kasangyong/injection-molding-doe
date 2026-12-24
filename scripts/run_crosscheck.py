"""Compare the Python models with an independent R implementation (scripts/crosscheck.R). Batches 1-768 only.

Steps: write the two inputs R needs (terms kept in the reduced weight model, the logistic C), run Rscript,
then compare every number. Outputs reports/crosscheck/comparison.csv and crosscheck_summary.json.
R is found from the R_SCRIPT environment variable, else `Rscript` on PATH, else the default user install.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from doe import config, design, fit, io

OUT = config.ROOT / "reports" / "crosscheck"
OUT.mkdir(parents=True, exist_ok=True)
MINITAB = config.ROOT / "reports" / "minitab"


def rscript() -> str:
    env = os.environ.get("R_SCRIPT")
    if env:
        return env
    found = shutil.which("Rscript")
    if found:
        return found
    for base in [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "R", Path("C:/Program Files/R")]:
        hits = sorted(base.glob("R-*/bin/Rscript.exe"))
        if hits:
            return str(hits[-1])
    raise SystemExit("Rscript not found: install R and the car package, or set R_SCRIPT")


df = io.load()
fitted = fit.fit_all(df)
summary = json.loads((config.TABLES / "analyze_summary.json").read_text(encoding="utf-8"))
kept = summary["rsm_w_mean"]["kept_terms"]
assert kept == fitted.terms["w_mean"], "reduced terms in analyze_summary.json differ from a fresh fit"
(OUT / "reduced_terms_w_mean.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
(OUT / "logit_C.txt").write_text(f"{fitted.logit_C!r}\n", encoding="utf-8")

run = subprocess.run([rscript(), "scripts/crosscheck.R"], cwd=config.ROOT, capture_output=True, text=True)
if run.returncode != 0:
    raise SystemExit(run.stderr)
r_version = run.stdout.strip()
r = pd.read_csv(OUT / "r_results.csv")

ref = json.loads((MINITAB / "python_reference.json").read_text(encoding="utf-8"))
rows: list[dict[str, object]] = []


def add(section: str, response: str, term: str, stat: str, py: float) -> None:
    sel = r[(r["section"] == section) & (r["response"] == response) & (r["term"] == term) & (r["stat"] == stat)]
    rv = float(sel["value"].iloc[0]) if len(sel) == 1 else float("nan")
    rows.append({"section": section, "response": response, "term": term, "stat": stat, "python": py, "r": rv})


r_name = {"Residual": "Residuals", "Intercept": "(Intercept)"}
for resp in ["w_mean", "ln_s", "energy_clean"]:
    for term, v in ref[f"anova_general_factorial_{resp}"].items():
        add("anova_type2", resp, r_name.get(term, term), "SS", v["Adj SS (Type II)"])
        add("anova_type2", resp, r_name.get(term, term), "DF", v["DF"])
        if v["F"] is not None:
            add("anova_type2", resp, r_name.get(term, term), "F", v["F"])
    for term, v in ref[f"anova_type3_{resp}"].items():
        add("anova_type3", resp, r_name.get(term, term), "SS", v["Adj SS"])
        if v["F"] is not None:
            add("anova_type3", resp, r_name.get(term, term), "F", v["F"])
    for term, v in ref[f"rsm_full_coded_coef_{resp}"].items():
        add("rsm_full_coef", resp, term, "coef", v)
    for stat in ["S", "R2", "R2_adj", "R2_pred"]:
        add("rsm_full_summary", resp, "model", stat, ref[f"rsm_full_summary_{resp}"][stat])

red = pd.read_csv(config.TABLES / "analyze_rsm_reduced_w_mean.csv", index_col=0)
for term, row in red.iterrows():
    for stat in ["coef", "se", "t"]:
        add("rsm_reduced", "w_mean", str(term), stat, float(row[stat]))

assert fitted.logit is not None
p_py = fitted.logit.predict_proba(fit.X_of(df))[:, 1]
for b, p in zip(df["batch"], p_py, strict=True):
    add("logit_fitted", "is_G", str(int(b)), "p", float(p))

cmp_ = pd.DataFrame(rows)
cmp_["abs_diff"] = (cmp_["python"] - cmp_["r"]).abs()
cmp_["rel_diff"] = cmp_["abs_diff"] / cmp_["python"].abs().clip(lower=1e-12)
cmp_.to_csv(OUT / "comparison.csv", index=False)

by = []
for (section, resp), grp in cmp_.groupby(["section", "response"], sort=False):
    by.append({"section": section, "response": resp, "n": int(len(grp)), "missing_in_r": int(grp["r"].isna().sum()),
               "max_abs_diff": float(grp["abs_diff"].max()), "max_rel_diff": float(grp["rel_diff"].max())})
# The production logistic model stops at scikit-learn's default tolerance (1e-4). Refit with a tight tolerance to
# show the remaining gap to R is the stopping rule, not a different model. The production model is not changed:
# it is the one the sealed validation used.
Xf = design.features(pd.DataFrame(fit.X_of(df), columns=config.FACTORS), design.rsm_terms()).to_numpy()
tight = LogisticRegression(C=fitted.logit_C, max_iter=100000, tol=1e-10).fit(Xf, df["is_G"].to_numpy())
p_r = cmp_.loc[cmp_["section"] == "logit_fitted", "r"].to_numpy()
logit_gap = {"production_tol_1e-4_max_abs_p_diff": float(np.abs(p_py - p_r).max()),
             "tight_tol_1e-10_max_abs_p_diff": float(np.abs(tight.predict_proba(Xf)[:, 1] - p_r).max()),
             "production_vs_tight_window_rule_flips": int(np.sum((p_py >= 0.9) != (tight.predict_proba(Xf)[:, 1] >= 0.9)))}
info = r[r["section"] == "logit_info"].set_index("stat")["value"].to_dict()
out = {"r_version": r_version, "n_numbers": int(len(cmp_)), "missing_in_r": int(cmp_["r"].isna().sum()),
       "logit_converged_in_r": bool(info.get("converged", 0) == 1), "logit_C": fitted.logit_C, "logit_tolerance_check": logit_gap, "by_section": by,
       "worst": cmp_.sort_values("rel_diff", ascending=False).head(5).to_dict(orient="records")}
(OUT / "crosscheck_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ["r_version", "n_numbers", "missing_in_r", "logit_converged_in_r", "logit_tolerance_check"]}))
print(pd.DataFrame(by).to_string(index=False))
assert np.isfinite(cmp_["r"]).all(), "some numbers were not produced by R"
