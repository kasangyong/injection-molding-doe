"""Tolerance sensitivity: how the conclusions move when the assumed weight tolerance (+/-0.05 g) changes.

The tolerance is an assumption (no drawing exists). For each candidate tolerance:
1. share of the design grid inside the overlaid-contour window (models fit on batches 1-768, nothing refit);
2. Cpk at the recommended start point and the ceiling Cpk with the mean exactly on target, both with the SD of
   batch means at fixed settings (0.033 g, pure error);
3. post hoc: share of the validation batches inside that window that came out G and within tolerance.
   Uses the predictions saved by the one-shot validation. Changes no verdict.
Outputs reports/tables/tolerance_sensitivity.csv, tolerance_summary.json, reports/figures/tolerance_sensitivity.png.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, fit, io, optimize, plotting, spc

SIGMA = spc.PROVISIONAL_SIGMA  # 0.033 g, SD of batch means at fixed settings (pure error)
CPK_GOAL = 1.33
DELTA_FOR_GOAL = CPK_GOAL * 3 * SIGMA  # tolerance at which a perfectly centred process reaches Cpk 1.33
TOLS = [0.03, 0.05, 0.08, 0.10, round(DELTA_FOR_GOAL, 3)]
T = config.TARGET_WEIGHT

df = io.load()
fitted = fit.fit_all(df)
pred = optimize.predict(fitted, optimize.grid())
imp = json.loads((config.TABLES / "improve_summary.json").read_text(encoding="utf-8"))
start = imp["consensus_optimum"]
val = pd.read_csv(config.TABLES / "validate_predictions.csv")


def window(p: pd.DataFrame, delta: float) -> pd.Series:
    return (p["p_G"] >= 0.9) & ((p["w_mu"] - T).abs() <= delta) & (p["s_pred"] <= fitted.s_max)


# the saved validation window must equal this rule at the registered tolerance
assert (window(val, config.DELTA) == val["window"].astype(bool)).all(), "window rule differs from the validation"
assert np.isclose(window(pred, config.DELTA).mean(), imp["window_share"]), "grid window differs from Improve"

rows = []
for d in TOLS:
    w_grid = window(pred, d)
    w_val = window(val, d)
    inside = val[w_val]
    ok = (inside["is_G"] == 1) & ((inside["w_mean"] - T).abs() <= d)
    g_all = val[(val["is_G"] == 1) & val["w_mean"].notna()]
    rows.append({
        "tolerance_g": d,
        "window_share_of_grid": float(w_grid.mean()),
        "cpk_at_start_point": float((d - abs(start["w_mu"] - T)) / (3 * SIGMA)),
        "cpk_ceiling_centred": float(d / (3 * SIGMA)),
        "val_in_window_n": int(w_val.sum()),
        "val_in_window_conforming_n": int(ok.sum()),
        "val_in_window_conforming_share": float(ok.mean()) if len(inside) else float("nan"),
        "val_all_G_within_tol_share": float(((g_all["w_mean"] - T).abs() <= d).mean()),
    })
tab = pd.DataFrame(rows)
tab.to_csv(config.TABLES / "tolerance_sensitivity.csv", index=False)
out = {
    "label": "추가 분석. 공차는 가정이다. 검증 배치 열은 사후 분석이며 판정을 바꾸지 않는다",
    "sigma_batch_mean_fixed_settings_g": SIGMA,
    "tolerance_for_cpk_1_33_if_centred_g": DELTA_FOR_GOAL,
    "start_point_predicted_weight_g": start["w_mu"],
    "rows": rows,
}
(config.TABLES / "tolerance_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(tab.to_string(index=False))

# ---------------------------------------------------------------- figure: three small panels, shared x
plotting.setup()
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharex=True)
x = tab["tolerance_g"].to_numpy()
reg = config.DELTA


def mark_registered(ax: plt.Axes) -> None:
    ax.axvline(reg, color=plotting.AXIS, lw=1, ls="--", zorder=0)


ax = axes[0]
ax.plot(x, tab["window_share_of_grid"] * 100, color=plotting.SERIES[0], lw=2, marker="o", ms=6)
for xi, v in zip(x, tab["window_share_of_grid"] * 100, strict=True):
    first = xi == x[0]  # left of the first point sits on the y tick labels
    ax.annotate(f"{v:.1f}%", (xi, v), xytext=(8, -2) if first else (-6, 7), textcoords="offset points",
                ha="left" if first else "right", va="center" if first else "baseline", fontsize=8.5)
ax.set_title("운전 창 넓이 (격자 중 비율)", fontsize=10.5, loc="left")
ax.set_ylim(0, 14)
ax.set_ylabel("%")
mark_registered(ax)

ax = axes[1]
ax.plot(x, tab["cpk_ceiling_centred"], color=plotting.SERIES[0], lw=2, marker="o", ms=6, label="평균이 목표에 있을 때")
ax.plot(x, tab["cpk_at_start_point"], color=plotting.SERIES[1], lw=2, marker="o", ms=4, ls=":", label="권장 시작 조건 (거의 겹침)")
ax.axhline(CPK_GOAL, color=plotting.TEXT_2, lw=1)
ax.text(0.074, CPK_GOAL + 0.02, "Cpk 1.33", fontsize=8.5, color=plotting.TEXT_2, va="bottom")
ax.set_title("기대 Cpk (배치 평균 SD 0.033 g)", fontsize=10.5, loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.88), fontsize=8.5)
mark_registered(ax)

ax = axes[2]
share = tab["val_in_window_conforming_share"] * 100
ax.plot(x, share, color=plotting.SERIES[0], lw=2, marker="o", ms=6)
for xi, v, n, k in zip(x, share, tab["val_in_window_n"], tab["val_in_window_conforming_n"], strict=True):
    ax.annotate(f"{k}/{n}", (xi, v), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=8.5)
ax.set_ylim(-5, 105)
ax.set_title("검증 배치: 창 안에서 공차 안 (사후)", fontsize=10.5, loc="left")
ax.set_ylabel("%")
mark_registered(ax)

for ax in axes:
    ax.set_xlabel("무게 공차 ± (g)")
    ax.set_xticks(x, [f"{v:.2f}" if v < 0.13 else f"{v:.3f}" for v in x], fontsize=8.5)
best = tab.iloc[-1]
plotting.headline(
    fig, "공차 민감도 분석: 무게 공차 가정",
    "점선 = 본문에서 쓴 가정 공차 ±0.05 g. 마지막 점은 평균이 목표에 있을 때 Cpk 1.33이 되는 공차",
    f"Cpk 1.33에는 공차 ±{DELTA_FOR_GOAL:.3f} g 이상이 필요. 그때 창 안 검증 배치 "
    f"{int(best['val_in_window_conforming_n'])}/{int(best['val_in_window_n'])}이 공차 안",
)
plotting.source(fig, "검증 배치 패널은 저장된 검증 예측으로 계산한 사후 분석이며 판정(V1~V5)을 바꾸지 않는다")
plotting.save(fig, config.FIGURES / "tolerance_sensitivity.png")
