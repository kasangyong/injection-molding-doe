"""Dispersion: where the weight variation comes from and how much the six settings can remove (batches 1-768).

1. Variance components from quasi-replicates: G batches sharing (Tinj, tinj, Pinj, Ph) differ only in Bp and th,
   which have no weight effect (analyze.md), so they act as replicates.
   - within-batch (shot to shot, 5 shots per batch): pooled variance of the shots in a batch
   - between-batch at fixed settings: pure-error variance of batch means minus within / 5
   - one shot: between + within
2. The ln(s) model (reduced RSM of the log within-batch SD): how far the settings move the within-batch SD,
   over the whole grid and inside the operating window.
3. What a Cpk of 1.33 at the assumed +/-0.05 g tolerance would need, against what the settings can reach.
Outputs reports/tables/dispersion_summary.json and reports/figures/dispersion_components.png.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import digamma

from doe import config, fit, io, optimize, plotting

CPK_GOAL = 1.33
D = config.DELTA
df = io.load()
fitted = fit.fit_all(df)
g = fit.g_frame(df, "w_mean")
shots = [f"P{i}_weight" for i in range(1, 6)]
assert (g[shots].notna().sum(axis=1) >= 4).all()

# ---------------------------------------------------------------- 1. variance components
cell = ["Tinj", "tinj", "Pinj", "Ph"]
grp = g.groupby(cell)
n_cell = grp.size()
var_mean_pe = float(((g["w_mean"] - grp["w_mean"].transform("mean")) ** 2).sum() / (n_cell - 1).sum())
var_within = float((g["w_sd"] ** 2).mean())
k = float(g[shots].notna().sum(axis=1).mean())  # shots per batch (5, a few batches 4)
var_between = max(var_mean_pe - var_within / k, 0.0)
sd = {
    "within_batch_shot_to_shot": np.sqrt(var_within),
    "between_batch_fixed_settings": np.sqrt(var_between),
    "batch_mean_fixed_settings": np.sqrt(var_mean_pe),
    "one_shot_fixed_settings": np.sqrt(var_between + var_within),
}
need = D / (3 * CPK_GOAL)  # largest SD that gives Cpk 1.33 with the mean on target

# ---------------------------------------------------------------- 2. ln(s) model over the grid and the window
pred = optimize.predict(fitted, optimize.grid())
win = optimize.in_window(pred, fitted.s_max)
# exp(E[ln s]) of a 5-shot SD is about 0.87 sigma (ln s of a chi-square(4) SD is biased low). The optimizer keeps
# the uncorrected value (it is part of the sealed models); here sigma is recovered for the capability arithmetic.
NU = 4  # 5 shots per batch
LN_BIAS = float(np.exp((digamma(NU / 2) + np.log(2 / NU)) / 2))  # exp(E[ln s]) / sigma
s_grid = pred["s_pred"] / LN_BIAS
s_win = pred.loc[win, "s_pred"] / LN_BIAS
imp = json.loads((config.TABLES / "improve_summary.json").read_text(encoding="utf-8"))
s_start = float(imp["consensus_optimum"]["s_pred"]) / LN_BIAS
s_best_win = float(s_win.min())


def one_shot(s_within: float) -> float:
    return float(np.sqrt(var_between + s_within**2))


out = {
    "label": "추가 분석. 분석 배치(1~768)만 쓴다. 공차 ±0.05 g는 가정. 배치 간 SD가 조건과 무관하다고 가정(132셀 합동, 검정 안 함)",
    "ln_s_bias_factor_exp_mean_ln_s_over_sigma": LN_BIAS,
    "note_s_within_pred": "ln(s) 모형 예측을 LN_BIAS로 나눠 sigma로 되돌린 값. 최적화 코드의 s_pred는 보정 전 값",
    "shots_per_batch_mean": k,
    "cells": int(len(n_cell)),
    "df_pure_error": int((n_cell - 1).sum()),
    "sd_g": {kk: float(v) for kk, v in sd.items()},
    "share_of_one_shot_variance": {"between_batch": var_between / (var_between + var_within),
                                   "within_batch": var_within / (var_between + var_within)},
    "ln_s_model": {"kept_terms": fitted.terms["ln_s"], "R2_reduced": float(fitted.rsm["ln_s"].result.rsquared)},  # type: ignore[union-attr]
    "s_within_pred": {"grid_min": float(s_grid.min()), "grid_median": float(s_grid.median()), "grid_max": float(s_grid.max()),
                      "window_min": s_best_win, "window_median": float(s_win.median()), "start_point": s_start},
    "cpk_ceiling_mean_on_target": {
        "batch_mean_basis": D / (3 * sd["batch_mean_fixed_settings"]),
        "one_shot_basis_pooled_within": D / (3 * sd["one_shot_fixed_settings"]),
        "one_shot_basis_start_point": D / (3 * one_shot(s_start)),
        "one_shot_basis_best_window_point": D / (3 * one_shot(s_best_win)),
        "one_shot_if_within_were_zero": D / (3 * sd["between_batch_fixed_settings"]),
    },
    "sd_needed_for_cpk_1_33_g": need,
    "reduction_factor_needed_one_shot_start_point": one_shot(s_start) / need,
    "tolerance_for_cpk_1_33_g": {"batch_mean_basis": 3 * CPK_GOAL * sd["batch_mean_fixed_settings"],
                                 "one_shot_basis_start_point": 3 * CPK_GOAL * one_shot(s_start)},
}
(config.TABLES / "dispersion_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------- figure: SDs against the SD a Cpk of 1.33 needs
plotting.setup()
fig, ax = plt.subplots(figsize=(9.5, 3.9))
bars = [
    ("배치 안 (샷 간), 합동 제곱평균", sd["within_batch_shot_to_shot"], plotting.NEUTRAL),
    ("배치 안, 권장 조건 예측 σ", s_start, plotting.NEUTRAL),
    ("배치 간 (같은 조건)", sd["between_batch_fixed_settings"], plotting.NEUTRAL),
    ("배치 평균 (같은 조건)", sd["batch_mean_fixed_settings"], plotting.SERIES[0]),
    ("샷 하나, 권장 조건", one_shot(s_start), plotting.SERIES[0]),
]
y = np.arange(len(bars))[::-1]
for yi, (_name, v, c) in zip(y, bars, strict=True):
    ax.barh(yi, v, height=0.55, color=c)
    ax.text(v, yi, f"  {v:.3f} g  (Cpk 상한 {D / (3 * v):.2f})" if c != plotting.NEUTRAL else f"  {v:.3f} g",
            va="center", fontsize=9, color=plotting.TEXT)
ax.set_yticks(y, [b[0] for b in bars], fontsize=9)
ax.axvline(need, color=plotting.TEXT, lw=1.2)
ax.text(need, y[0] + 0.55, f"  Cpk 1.33에 필요한 SD {need:.4f} g", fontsize=8.5, color=plotting.TEXT, ha="left")
ax.set_xlim(0, 0.062)
ax.set_ylim(-0.6, len(bars) - 0.2)
ax.set_xlabel("표준편차 (g)")
plotting.headline(
    fig, "산포 분해: 무게 표준편차의 출처",
    "같은 4개 조건(Tinj, tinj, Pinj, Ph)에서 Bp·th만 다른 G 배치를 반복으로 보고 나눴다. 파란 막대가 공차와 비교할 SD",
    f"배치 안 산포를 0으로 만들어도 배치 간 SD {sd['between_batch_fixed_settings']:.3f} g만으로 Cpk 상한 "
    f"{out['cpk_ceiling_mean_on_target']['one_shot_if_within_were_zero']:.2f}. 조건 최적화로는 1.33에 못 미친다",
)
plotting.source(fig, "Cpk 상한 = 0.05 / (3 × SD), 평균이 목표에 정확히 있을 때. 공차 ±0.05 g는 가정. 배치 간 SD는 132셀 합동값으로, "
                     "조건과 무관하다고 가정했다\n위 두 회색 막대는 계산 방식이 다르다(합동은 큰 배치에 끌려 올라간 제곱평균, 권장 조건은 ln(s) 모형 예측을 σ로 보정한 값)")
plotting.save(fig, config.FIGURES / "dispersion_components.png")
