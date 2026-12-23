"""Control: factor sensitivity at the recommended point, I-MR chart of model residuals, control-plan numbers.

Uses the analysis batches (1-768) for every limit. Validation results are read only to report them, never to
reset limits.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, design, fit, io, optimize, plotting

plotting.setup()
df = io.load()
fitted = fit.fit_gp_weight(df, fit.fit_all(df))
imp = json.loads((config.TABLES / "improve_summary.json").read_text(encoding="utf-8"))
out: dict[str, object] = {}

# ---------------------------------------------------------------- 1. sensitivity at the candidates
budget = config.DELTA / 4  # a factor may use a quarter of the weight tolerance
cands = {"desirability": imp["optimum"], "consensus": imp["consensus_optimum"]}
rows = []
for name, point in cands.items():
    base = pd.DataFrame([{f: point[f] for f in config.FACTORS}])
    cb = design.code(base)
    for f in config.FACTORS:
        lo, hi = config.RANGES[f]
        h = 0.02  # coded step for the central difference
        up, dn = cb.copy(), cb.copy()
        up[f] = np.clip(cb[f] + h, -1, 1)
        dn[f] = np.clip(cb[f] - h, -1, 1)
        step = float(up[f].iloc[0] - dn[f].iloc[0]) * (hi - lo) / 2  # natural units
        pu, pd_ = optimize.predict(fitted, up), optimize.predict(fitted, dn)
        for model, col in [("RSM", "w_mu"), ("GP", "w_mu_gp")]:
            slope = float(pu[col].iloc[0] - pd_[col].iloc[0]) / step  # g per natural unit
            allow = budget / abs(slope) if abs(slope) > 1e-9 else float("inf")
            rows.append({"point": name, "model": model, "factor": f, "unit": config.UNITS[f],
                         "slope_g_per_unit": slope, "allowed_dev_for_quarter_tol": allow})
sens = pd.DataFrame(rows)
sens.to_csv(config.TABLES / "control_sensitivity.csv", index=False)
out["sensitivity_consensus"] = sens[sens["point"] == "consensus"].to_dict(orient="records")

# ---------------------------------------------------------------- 2. I-MR of reduced-RSM residuals in batch order
gw = fit.g_frame(df, "w_mean").sort_values("batch")
resid = gw["w_mean"].to_numpy() - fitted.rsm["w_mean"].predict(fit.X_of(gw))
mr = np.abs(np.diff(resid))
mr_bar = float(mr.mean())
sigma = mr_bar / 1.128
ucl_i, lcl_i = 3 * sigma, -3 * sigma
ucl_mr = 3.267 * mr_bar
ooc = np.where((resid > ucl_i) | (resid < lcl_i))[0]
# rule 2 (Western Electric / Minitab test 2): 9 points in a row on one side of the centre line
side = np.sign(resid)
run, runs9 = 1, 0
for i in range(1, len(side)):
    run = run + 1 if side[i] == side[i - 1] else 1
    if run == 9:
        runs9 += 1
out["imr_residuals"] = {"n": int(len(resid)), "sigma_mr": sigma, "sd_overall": float(resid.std(ddof=1)),
                        "ucl_i": ucl_i, "n_beyond_3sigma": int(len(ooc)), "n_runs_of_9": runs9,
                        "ucl_mr": ucl_mr, "n_mr_beyond": int((mr > ucl_mr).sum())}
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
axes[0].plot(gw["batch"], resid, color=plotting.SERIES[0], lw=0.7, marker="o", ms=2.2)
axes[0].scatter(gw["batch"].to_numpy()[ooc], resid[ooc], color=plotting.SERIES[7], s=18, zorder=5)
for v, ls in [(0, "-"), (ucl_i, "--"), (lcl_i, "--")]:
    axes[0].axhline(v, color=plotting.SERIES[7] if ls == "--" else plotting.TEXT_2, lw=0.9, ls=ls)
axes[0].set_ylabel("잔차 (g)")
axes[0].set_title(f"I 관리도: UCL/LCL ±{ucl_i:.3f} g", fontsize=10)
axes[1].plot(gw["batch"].to_numpy()[1:], mr, color=plotting.SERIES[1], lw=0.7, marker="o", ms=2)
axes[1].axhline(mr_bar, color=plotting.TEXT_2, lw=0.9)
axes[1].axhline(ucl_mr, color=plotting.SERIES[7], lw=0.9, ls="--")
axes[1].set_ylabel("이동 범위 (g)")
axes[1].set_xlabel("배치 번호 (실행 순서인지 알 수 없음)")
axes[1].set_title(f"MR 관리도: UCL {ucl_mr:.3f} g", fontsize=10)
fig.tight_layout()
plotting.headline(fig, "I-MR 관리도: 무게 축소 모형 잔차",
                  f"축소 RSM 잔차, 분석 G 배치 {len(resid)}개를 배치 번호 순으로. 이웃 배치 차이로 본 σ {sigma:.3f} g, "
                  f"전체 잔차 SD {resid.std(ddof=1):.3f} g. 이웃 배치는 무게 효과가 없는 Bp·th만 다르다",
                  f"3σ 밖 {len(ooc)}개는 시간 드리프트보다 모형이 놓친 조건 효과로 보인다")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "control_imr_residuals.png")

# ---------------------------------------------------------------- 3. numbers for the control plan
gs = fit.g_frame(df, "w_sd")
out["within_sd_reference"] = {"median": float(gs["w_sd"].median()), "p90": float(gs["w_sd"].quantile(0.9))}
out["between_batch_sd"] = {"rsm": float(np.sqrt(fitted.rsm["w_mean"].result.scale)),  # type: ignore[union-attr]
                           "gp_cv_rmse": float(pd.read_csv(config.TABLES / "analyze_cv_regression.csv")
                                               .set_index("response").loc["w_mean", "rmse_gp"])}
if config.VALIDATION_RESULT.exists():
    out["validation_result_read_only"] = json.loads(config.VALIDATION_RESULT.read_text(encoding="utf-8"))
(config.TABLES / "control_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "validation_result_read_only"}, indent=1, ensure_ascii=False))
