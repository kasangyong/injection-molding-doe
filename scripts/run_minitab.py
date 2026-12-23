"""Export CSVs and Python reference numbers for a side-by-side check in Minitab (batches 1-768 only).

Outputs reports/minitab/: minitab_g_batches.csv, minitab_all_batches.csv, python_reference.json.
The Minitab steps are in docs/appendix-minitab.md.
"""

from __future__ import annotations

import json

import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from doe import config, design, fit, io, models

OUT = config.ROOT / "reports" / "minitab"
OUT.mkdir(parents=True, exist_ok=True)
df = io.load()

cols = ["batch", *config.FACTORS]
g = fit.g_frame(df, "w_mean")[[*cols, "w_mean", "ln_s", "energy_clean"]]
g.to_csv(OUT / "minitab_g_batches.csv", index=False)
df[[*cols, "label_viability", "is_G"]].to_csv(OUT / "minitab_all_batches.csv", index=False)

ref: dict[str, object] = {}
for resp in ["w_mean", "ln_s", "energy_clean"]:
    frame = fit.g_frame(df, resp)
    an = models.anova_categorical(frame, resp)
    ref[f"anova_general_factorial_{resp}"] = {
        t: {"DF": float(r["df"]), "Adj SS (Type II)": float(r["sum_sq"]), "F": float(r["F"]) if not np.isnan(r["F"]) else None}
        for t, r in an.iterrows()
    }
    # Minitab's "Adj SS" is Type III with sum-to-zero (effect) coding
    main = " + ".join(f"C({f}, Sum)" for f in config.FACTORS)
    t3 = anova_lm(smf.ols(f"{resp} ~ ({main}) ** 2", data=frame).fit(), typ=3)
    ref[f"anova_type3_{resp}"] = {
        str(t).replace(", Sum)", "").replace("C(", ""): {"DF": float(r["df"]), "Adj SS": float(r["sum_sq"]),
                                                         "F": float(r["F"]) if not np.isnan(r["F"]) else None}
        for t, r in t3.iterrows()
    }
    coded = design.code(frame)
    full = models.fit_ols(coded, frame[resp], design.rsm_terms())
    ref[f"rsm_full_coded_coef_{resp}"] = {k: float(v) for k, v in full.params.items()}
    ref[f"rsm_full_summary_{resp}"] = models.model_summary(full)
(OUT / "python_reference.json").write_text(json.dumps(ref, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT}")
