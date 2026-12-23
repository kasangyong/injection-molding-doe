"""Redraw the two validation figures from the saved one-shot results (no refit, no data access).

scripts/run_validate.py is locked after its single run, so its figures are redrawn here from
reports/tables/validate_predictions.csv and reports/validation_result.json. Numbers are unchanged.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, plotting

res = json.loads(config.VALIDATION_RESULT.read_text(encoding="utf-8"))
val = pd.read_csv(config.TABLES / "validate_predictions.csv")
plotting.setup()

# 1. predicted vs actual weight
gw = val[(val["is_G"] == 1) & val["w_mean"].notna()]
lo, hi = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, col, name, r in [(axes[0], "w_mu", "축소 RSM (주 모형)", res["V1"]["rmse"]),
                         (axes[1], "w_mu_gp", "GP (보조)", res["V1g"]["rmse"])]:  # fmt: skip
    ax.scatter(gw[col], gw["w_mean"], s=14, color=plotting.SERIES[0], alpha=0.75)
    lims = [min(gw[col].min(), gw["w_mean"].min()) - 0.05, max(gw[col].max(), gw["w_mean"].max()) + 0.05]
    ax.plot(lims, lims, color=plotting.TEXT_2, lw=0.9)
    ax.axhspan(lo, hi, color=plotting.SERIES[2], alpha=0.12)
    ax.set_title(f"{name}: RMSE {r:.4f} g", fontsize=10)
    ax.set_xlabel("예측 무게 (g)")
axes[0].set_ylabel("실제 무게 (g)")
fig.tight_layout()
above = float((gw["w_mean"] > gw["w_mu"]).mean())
plotting.headline(fig, "예측 대 실제 무게: 검증 G 배치",
                  f"769~1000배치 중 G {len(gw)}개(처음 보는 조건). 회색 선 = 예측과 실제가 같은 곳, 초록 띠 = 목표 5.645 ± 0.05 g(가정)",
                  f"축소 RSM 패널에서 점의 {above:.0%}가 대각선 위에 있다(실제가 예측보다 무거움)")  # fmt: skip
plotting.source(fig)
plotting.save(fig, config.FIGURES / "validate_weight_pred.png")

# 2. operating window vs actual label
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for lab, name in [("G", "G 성형 가능"), ("Y", "Y 미성형"), ("R", "R 성형 불가")]:
    sub = val[val["label_viability"] == lab]
    ax.scatter(sub["Tinj"], sub["Pinj"], s=np.where(sub["window"], 46, 16), color=plotting.LABEL_COLOR[lab],
               edgecolor=plotting.TEXT, linewidths=np.where(sub["window"], 0.9, 0.0), label=name, alpha=0.85)  # fmt: skip
ax.set_xlabel("사출 온도 Tinj (°C)")
ax.set_ylabel("사출 압력 Pinj (bar)")
ax.legend(title="실제 라벨", loc="upper left", bbox_to_anchor=(1.01, 1.0))
v4 = res["V4"]
plotting.headline(fig, "검증 배치 산점도: 운전 창과 실제 라벨",
                  "232배치. 테두리 있는 큰 점 = 사전 등록한 운전 창 안. 색 = 실제 라벨",
                  f"창 안 G 비율 {v4['G_rate_inside']:.0%}({v4['n_inside']}배치) 대 창 밖 {v4['G_rate_outside']:.0%}")  # fmt: skip
plotting.source(fig)
plotting.save(fig, config.FIGURES / "validate_window.png")
print("ok")
