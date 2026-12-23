"""Lack-of-fit test with quasi-replicates (post-hoc, after Analyze; batches 1-768 only).

Bp and th have no detectable effect on weight (analyze.md: partial eta^2 <= 0.005, Holm p = 1.0), so the up to
four G batches that share (Tinj, tinj, Pinj, Ph) and differ only in Bp and th are treated as replicates. Their
pooled within-cell variance estimates pure error; the reduced RSM's residual SS splits into pure error and lack
of fit, as in Minitab's lack-of-fit table.

The cell is the set of factors used by the reduced model (Tinj, tinj, Pinj, Ph, plus th where the model keeps it),
so fitted values are constant within a cell and the split is valid.
"""

from __future__ import annotations

import json

import numpy as np
from scipy import stats

from doe import config, design, fit, io, models

df = io.load()
out: dict[str, object] = {}
for resp in ["w_mean", "ln_s", "energy_clean"]:
    g = fit.g_frame(df, resp)
    coded = design.code(g)
    terms = models.backward_eliminate(coded, g[resp], design.rsm_terms())  # same rule as fit.fit_all
    used = {p.removesuffix("^2") for t in terms for p in t.split(":")}
    cell = [f for f in config.FACTORS if f in used]
    grp = g.groupby(cell)[resp]
    ss_pe = float(((g[resp] - grp.transform("mean")) ** 2).sum())
    df_pe = int(len(g) - grp.ngroups)
    res = models.fit_ols(coded, g[resp], terms)
    ss_res, df_res = float(res.ssr), int(res.df_resid)
    ss_lof, df_lof = ss_res - ss_pe, df_res - df_pe
    f = (ss_lof / df_lof) / (ss_pe / df_pe)
    out[resp] = {
        "cell_factors": cell, "n": int(len(g)), "cells": int(grp.ngroups), "df_pure_error": df_pe, "sd_pure_error": float(np.sqrt(ss_pe / df_pe)),
        "df_lack_of_fit": df_lof, "F_lof": float(f), "p_lof": float(stats.f.sf(f, df_lof, df_pe)),
        "sd_rsm_residual": float(np.sqrt(res.scale)),
        "share_of_resid_ss_from_lof": ss_lof / ss_res,
    }
# the best any model could do on batch means, given pure error alone
sd_pe = out["w_mean"]["sd_pure_error"]  # type: ignore[index]
out["max_p_within_tol_if_model_perfect"] = float(2 * stats.norm.cdf(config.DELTA / sd_pe) - 1)
(config.TABLES / "lack_of_fit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=1))
