"""Post-hoc exploration after the one-shot validation. Changes no verdict.

1. Grouped CV on the analysis batches: folds by (Tinj, tinj, Pinj, Ph) cell, so quasi-replicates that differ only
   in Bp and th never sit on both sides of a fold. Tests whether the random-fold CV favoured the GP.
2. Where does the validation weight bias come from?
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from doe import config, fit, io, models, plotting

plotting.setup()
out: dict[str, object] = {}

# ---------------------------------------------------------------- 1. grouped CV (analysis batches only)
ana = io.load("analysis")
cell = ["Tinj", "tinj", "Pinj", "Ph"]
gw = fit.g_frame(ana, "w_mean")
X, y = fit.X_of(gw), gw["w_mean"].to_numpy()
groups = gw.groupby(cell).ngroup().to_numpy()
terms = fit.fit_all(ana).terms["w_mean"]
rows = []
for name, factory in [("RSM", lambda: models.RSM(terms)), ("GP", models.GPR)]:
    oof = np.empty(len(y))
    for tr, te in GroupKFold(10).split(X, y, groups):
        oof[te] = factory().fit(X[tr], y[tr]).predict(X[te])
    rows.append({"model": name, "grouped_cv_rmse": float(np.sqrt(np.mean((oof - y) ** 2)))})
out["grouped_cv_w_mean"] = rows
print(rows)

# ---------------------------------------------------------------- 2. validation bias
val = pd.read_csv(config.TABLES / "validate_predictions.csv")
vg = val[(val["is_G"] == 1) & val["w_mean"].notna()].copy()
vg["r_rsm"] = vg["w_mean"] - vg["w_mu"]
vg["r_gp"] = vg["w_mean"] - vg["w_mu_gp"]
out["bias"] = {
    "mean_r_rsm": float(vg["r_rsm"].mean()), "mean_r_gp": float(vg["r_gp"].mean()),
    "t_test_p_rsm": float(stats.ttest_1samp(vg["r_rsm"], 0).pvalue),
    "rmse_rsm_bias_removed": float(vg["r_rsm"].sub(vg["r_rsm"].mean()).pow(2).mean() ** 0.5),
    "rmse_gp_bias_removed": float(vg["r_gp"].sub(vg["r_gp"].mean()).pow(2).mean() ** 0.5),
    "share_positive_rsm": float((vg["r_rsm"] > 0).mean()),
}
# does the bias depend on the factors? regress residual on coded factors
coded = fit.design.code(vg)
lin = models.fit_ols(coded, vg["r_rsm"], list(config.FACTORS))
out["bias_on_factors_rsm"] = {k: {"coef": float(lin.params[k]), "p": float(lin.pvalues[k])} for k in lin.params.index}
out["bias_by_batch_tercile"] = {
    str(k): float(v) for k, v in vg.groupby(pd.qcut(vg["batch"], 3))["r_rsm"].mean().items()
}
# measured weights inside the window
ins = vg[vg["window"]]
out["inside_window_measured"] = {"n": int(len(ins)), "w_mean_mean": float(ins["w_mean"].mean()),
                                 "w_mu_mean": float(ins["w_mu"].mean()),
                                 "share_in_spec": float(ins["w_mean"].between(5.595, 5.695).mean()),
                                 "share_in_spec_if_target_shifted_by_bias": float(
                                     (ins["w_mean"] - out["bias"]["mean_r_rsm"]).between(5.595, 5.695).mean())}  # type: ignore[index]
# analysis-set residual mean, for comparison (should be ~0)
ana_r = gw["w_mean"].to_numpy() - fit.fit_all(ana).rsm["w_mean"].predict(X)
out["analysis_resid_mean"] = float(ana_r.mean())
(config.TABLES / "validate_explore.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))

# figure: residual distributions, analysis vs validation
fig, ax = plt.subplots(figsize=(7.2, 3.8))
bins = np.linspace(-0.4, 0.45, 45)
ax.hist(ana_r, bins=bins, alpha=0.6, density=True, color=plotting.NEUTRAL, label=f"분석 513 (평균 {ana_r.mean():+.3f})")
ax.hist(vg["r_rsm"], bins=bins, alpha=0.7, density=True, color=plotting.SERIES[1],
        label=f"검증 {len(vg)} (평균 {vg['r_rsm'].mean():+.3f})")
ax.axvline(0, color=plotting.TEXT_2, lw=0.8)
ax.set_xlabel("실제 − 예측 무게 (g), 축소 RSM")
ax.set_ylabel("밀도")
ax.legend()
plotting.headline(fig, "잔차 분포: 분석 배치 대 검증 배치",
                  "축소 RSM 잔차. 분석 배치(학습)와 검증 배치(처음 보는 조건) 비교",
                  f"검증 배치는 예측보다 평균 {vg['r_rsm'].mean():+.3f} g 무겁다")
plotting.source(fig, "사후 탐색: 판정 결과를 바꾸지 않는다")
plotting.save(fig, config.FIGURES / "validate_bias.png")
