"""Post-hoc check against the original paper (Pérez-González et al., Int J Adv Manuf Technol 147:2323-2343, 2026,
doi 10.1007/s00170-026-19387-6, CC BY 4.0). Changes no verdict.

The paper's Table 8 reports seven Pareto-optimal settings that the authors ran again on the same machine with the
same protocol (5 retained parts per batch). They are new batches that our models never saw, so they give an
outside look at the frozen weight model: are the measured weights inside our 95% prediction intervals, and is
there the same +0.07 g shift the validation batches showed?
Seven points from one later campaign: read as a sanity check, not as a verdict.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from doe import config, design, fit, io, plotting

# Table 8 of the paper: settings, predicted (their surrogate) and measured part weight (g)
PAPER = pd.DataFrame(
    [
        ("(1) Weight", 185, 0.6, 30, 9, 22, 4.2, 5.645, 5.648),
        ("(2) Energy", 190, 0.6, 22, 9, 22, 4.8, 5.625, 5.569),
        ("(3) Cycle time", 189, 0.5, 23, 9, 22, 4.0, 5.647, 5.636),
        ("(4) Weight-energy", 190, 0.6, 23, 9, 22, 4.7, 5.644, 5.623),
        ("(5) Weight-tc", 188, 0.6, 30, 9, 22, 4.0, 5.646, 5.650),
        ("(6) Energy-tc", 190, 0.6, 33, 7, 22, 4.0, 5.640, 5.691),
        ("(7) Global trade-off", 189, 0.6, 30, 8, 22, 4.0, 5.644, 5.632),
    ],
    columns=["case", *config.FACTORS, "paper_pred", "measured"],
)
OUT_CSV = config.TABLES / "paper_compare.csv"
OUT_JSON = config.TABLES / "paper_compare_summary.json"

df = io.load()  # analysis batches 1-768 only, as in every frozen model
fitted = fit.fit_all(df)
sealed = json.loads(config.CRITERIA.read_text(encoding="utf-8"))["models"]["terms"]["w_mean"]
assert fitted.terms["w_mean"] == sealed, "weight model differs from the sealed one"
assert fitted.logit is not None

X = design.code(PAPER[config.FACTORS]).to_numpy()
mu, psd = fitted.rsm["w_mean"].predict_dist(X)
tq = float(stats.t.ppf(0.975, float(fitted.rsm["w_mean"].result.df_resid)))  # type: ignore[union-attr]
out = PAPER.copy()
out["our_pred"] = mu
out["our_pi_low"] = mu - tq * psd
out["our_pi_high"] = mu + tq * psd
out["inside_our_pi"] = (out["measured"] - mu).abs() <= tq * psd
out["our_resid"] = out["measured"] - mu
out["paper_resid"] = out["measured"] - out["paper_pred"]
out["p_G"] = fitted.logit.predict_proba(X)[:, 1]
out["within_005_of_target"] = (out["measured"] - config.TARGET_WEIGHT).abs() <= 0.05
out.to_csv(OUT_CSV, index=False, float_format="%.4f")


def rmse(r: pd.Series) -> float:
    return float(np.sqrt(np.mean(r.to_numpy() ** 2)))


summary = {
    "label": "사후 분석. 논문 Table 8의 재현 배치 7개(분석에 쓰지 않은 새 배치)로 본 외부 점검. 판정은 바꾸지 않는다",
    "n": int(len(out)),
    "our_rmse_g": rmse(out["our_resid"]),
    "our_mean_resid_g": float(out["our_resid"].mean()),
    "paper_rmse_g": rmse(out["paper_resid"]),
    "paper_mean_resid_g": float(out["paper_resid"].mean()),
    "inside_our_95pi": int(out["inside_our_pi"].sum()),
    "within_005_of_target": int(out["within_005_of_target"].sum()),
    "min_p_G": float(out["p_G"].min()),
    "measured_range_g": [float(out["measured"].min()), float(out["measured"].max())],
}
OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
plotting.setup()
fig, ax = plt.subplots(figsize=(8.5, 4.0))
y = np.arange(len(out))[::-1]
ax.axvspan(config.TARGET_WEIGHT - 0.05, config.TARGET_WEIGHT + 0.05, color=plotting.LIGHT, lw=0)
ax.axvline(config.TARGET_WEIGHT, color=plotting.NEUTRAL, lw=1)
ax.hlines(y, out["our_pi_low"], out["our_pi_high"], color=plotting.SERIES[0], lw=2, alpha=0.35)
ax.scatter(out["our_pred"], y, s=50, color=plotting.SERIES[0], zorder=3, label="이 프로젝트 모형 예측 (95% 예측 구간)")
ax.scatter(out["paper_pred"], y, s=50, marker="D", color=plotting.SERIES[1], zorder=3, label="논문 모형 예측")
ax.scatter(out["measured"], y, s=70, marker="x", color=plotting.TEXT, zorder=4, linewidths=2, label="재현 배치 실측")
ax.set_yticks(y, out["case"], fontsize=9)
ax.set_xlabel("무게 평균 (g)")
ax.text(config.TARGET_WEIGHT, len(out) - 0.4, "목표 ±0.05 g", ha="center", va="bottom", fontsize=8.5, color=plotting.TEXT_2)
ax.set_ylim(-0.6, len(out) - 0.1)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=8.5)
plotting.headline(
    fig, "외부 재현 배치 예측 비교: 원 논문 Table 8",
    "논문 저자가 최적화 뒤 다시 찍은 7개 조건(분석에 쓰지 않은 새 배치). 회색 띠는 목표 ±0.05 g",
    f"이 프로젝트 모형은 7개 모두 가볍게 예측했다(평균 {summary['our_mean_resid_g']:+.3f} g). 실측은 7개 모두 95% 구간 안",
)
plotting.source(fig, "사후 분석: 판정은 바꾸지 않는다. 논문: Pérez-González 외 (2026) doi 10.1007/s00170-026-19387-6, CC BY 4.0")
plotting.save(fig, config.FIGURES / "paper_compare.png")
print(out[["case", "measured", "paper_pred", "our_pred", "our_resid", "inside_our_pi", "p_G"]].to_string(index=False))
print(json.dumps(summary, indent=2, ensure_ascii=False))
