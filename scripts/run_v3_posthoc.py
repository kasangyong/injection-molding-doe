"""Post-hoc look at the failed V3 (95% prediction-interval coverage). Changes no verdict.

Uses the predictions saved by the one-shot validation (reports/tables/validate_predictions.csv); nothing is refit.
Questions:
1. Is the miss caused by the interval width or by the shift of the validation batches?
   -> coverage of the residuals after removing their mean (in-sample, diagnostic only).
2. Would the startup procedure (control.md section 2) have fixed it?
   -> estimate the shift from k randomly drawn validation batches, apply it to the other batches, record coverage.
      Repeated 2,000 times per k. The batches used for the estimate are never scored.
3. How much wider would an unshifted interval need to be? -> width factor that reaches 0.95 coverage.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, plotting

rng = np.random.default_rng(config.SEED)
res_v = json.loads(config.VALIDATION_RESULT.read_text(encoding="utf-8"))
band = res_v["V3"]["band"]
pred = pd.read_csv(config.TABLES / "validate_predictions.csv")
g = pred[(pred["is_G"] == 1) & pred["w_mean"].notna()].reset_index(drop=True)
r = (g["w_mean"] - g["w_mu"]).to_numpy()  # actual - predicted
sd = g["w_psd"].to_numpy()
Z = 1.959963984540054


def cover(resid: np.ndarray, sd_: np.ndarray, k: float = 1.0) -> float:
    return float(np.mean(np.abs(resid) <= Z * k * sd_))


out: dict[str, object] = {"n": int(len(g)), "band": band, "label": "사후 분석. V3 판정(실패)은 바꾸지 않는다"}
out["coverage_as_registered"] = cover(r, sd)
out["mean_shift_g"] = float(r.mean())
out["coverage_after_removing_mean_shift_in_sample"] = cover(r - r.mean(), sd)

runs = []
for k in [1, 3, 5, 10]:
    cov = []
    for _ in range(2000):
        idx = rng.choice(len(g), size=k, replace=False)
        rest = np.setdiff1d(np.arange(len(g)), idx)
        cov.append(cover(r[rest] - r[idx].mean(), sd[rest]))
    c = np.array(cov)
    runs.append({"k": k, "median": float(np.median(c)), "p05": float(np.quantile(c, 0.05)),
                 "p95": float(np.quantile(c, 0.95)), "share_in_band": float(np.mean((c >= band[0]) & (c <= band[1])))})  # fmt: skip
out["startup_shift_from_k_batches"] = runs

ks = np.linspace(1, 2, 201)
needed = next(float(k) for k in ks if cover(r, sd, k) >= 0.95)
out["width_factor_for_95_without_shift"] = needed
(config.TABLES / "v3_posthoc.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))

plotting.setup()
fig, ax = plt.subplots(figsize=(8.5, 3.8))
labels = ["등록한 구간\n(판정 대상)", "치우침 제거\n(같은 데이터, 진단용)"] + [f"{d['k']}배치로\n치우침 추정" for d in runs]
vals = [out["coverage_as_registered"], out["coverage_after_removing_mean_shift_in_sample"]] + [d["median"] for d in runs]
lo = [0, 0] + [d["median"] - d["p05"] for d in runs]
hi = [0, 0] + [d["p95"] - d["median"] for d in runs]
x = np.arange(len(vals))
ax.axhspan(band[0], band[1], color=plotting.LIGHT, lw=0)
ax.text(len(vals) - 0.5, band[1], " 판정 기준 범위", va="bottom", ha="right", fontsize=8.5, color=plotting.TEXT_2)
colors = [plotting.SERIES[1]] + [plotting.NEUTRAL] * (len(vals) - 1)
ax.errorbar(x[2:], vals[2:], yerr=[lo[2:], hi[2:]], fmt="none", ecolor=plotting.TEXT_2, elinewidth=1, capsize=3)
ax.scatter(x, vals, s=60, color=colors, zorder=3)
for xi, v in zip(x, vals, strict=True):
    ax.text(xi + 0.08, v, f"{v:.3f}", va="center", fontsize=8.5, color=plotting.TEXT)
ax.set_xticks(x, labels, fontsize=8.5)
ax.set_ylim(0.80, 1.0)
for xi, d in zip(x[2:], runs, strict=True):
    if d["p05"] < 0.80:  # whisker runs off the axis: print where it ends
        ax.text(xi, 0.802, f"↓ {d['p05']:.2f}", ha="center", va="bottom", fontsize=8.5, color=plotting.TEXT_2)
ax.set_ylabel("95% 예측 구간 포함률")
plotting.headline(fig, "95% 예측 구간 포함률: V3 사후 분석",
                  f"검증 G {len(g)}배치. 오차 막대는 무작위 추출 2,000회의 5~95백분위. 추정에 쓴 배치는 채점에서 뺐다",
                  "V3 실패는 구간 폭보다 치우침 때문으로 보인다 (사후 진단)")  # fmt: skip
plotting.source(fig, "사후 분석: 사전 등록한 V3 판정(실패)은 바꾸지 않는다")
plotting.save(fig, config.FIGURES / "v3_posthoc.png")
