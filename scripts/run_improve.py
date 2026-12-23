"""Improve: desirability optimum, overlaid-contour window, probability window, robustness,
and the validation criteria file (plan 4.3, 4.4). Batches 1-768 only.

Run after run_analyze.py (reads its CV results).
"""

from __future__ import annotations

import json
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, design, fit, io, models, optimize, plotting

plotting.setup()
df = io.load()
fitted = fit.fit_gp_weight(df, fit.fit_all(df))
gw = fit.g_frame(df, "w_mean")
ge = fit.g_frame(df, "energy_clean")
gs = fit.g_frame(df, "ln_s")
bounds = optimize.Bounds(
    s_low=float(np.exp(fitted.rsm["ln_s"].predict(fit.X_of(gs)).min())),
    s_max=fitted.s_max,
    e_low=float(ge["energy_clean"].quantile(0.05)),
    e_high=float(ge["energy_clean"].quantile(0.95)),
)
out: dict[str, object] = {"bounds": bounds.__dict__}

# ---------------------------------------------------------------- grid search
G = optimize.grid()
pred = optimize.predict(fitted, G)
des = optimize.desirability(pred, bounds)
win = optimize.in_window(pred, bounds.s_max)
pconf = optimize.p_conform(pred, bounds.s_max)
prob_win = pconf >= config.P_CONF_MIN
res = pd.concat([optimize.natural(G), pred, des], axis=1)
res["window"] = win
res["p_conf"] = pconf
res["prob_window"] = prob_win
out["grid_points"] = int(len(G))
out["window_share"] = float(win.mean())
out["window_points"] = int(win.sum())
out["prob_window_share"] = float(prob_win.mean())
out["prob_window_points"] = int(prob_win.sum())
out["prob_window_inside_window_share"] = float((prob_win & win).sum() / max(prob_win.sum(), 1))
out["max_p_conf"] = float(pconf.max())

# supplementary: GP weight model in place of the RSM weight model
pv = optimize.gp_view(pred)
des_gp = optimize.desirability(pv, bounds)
win_gp = optimize.in_window(pv, bounds.s_max)
pconf_gp = optimize.p_conform(pv, bounds.s_max)
res["window_gp"] = win_gp
res["D_gp"] = des_gp["D"]
res["p_conf_gp"] = pconf_gp
out["gp"] = {
    "window_share": float(win_gp.mean()),
    "window_points": int(win_gp.sum()),
    "agreement_with_rsm_window": float((win_gp == win).mean()),
    "both_windows_points": int((win_gp & win).sum()),
    "max_p_conf": float(pconf_gp.max()),
    "prob_window_points": int((pconf_gp >= config.P_CONF_MIN).sum()),
}
bg = res.loc[des_gp["D"].idxmax()]
out["gp"]["optimum"] = {k: float(bg[k]) for k in [*config.FACTORS, "p_G", "w_mu_gp", "w_psd_gp", "w_mu", "s_pred",  # type: ignore[index]
                                                  "e_mu", "D_gp", "p_conf_gp"]}

best = res.loc[des["D"].idxmax()]
out["optimum"] = {k: float(best[k]) for k in [*config.FACTORS, "p_G", "w_mu", "w_psd", "s_pred", "e_mu", "D", "d_G",
                                               "d_w", "d_s", "d_E", "p_conf"]}
out["optimum"]["in_window"] = bool(best["window"])  # type: ignore[index]
out["optimum"]["cycle_time"] = float(config.CYCLE_CONST + best["tinj"] + best["th"])  # type: ignore[index]
top = res.sort_values("D", ascending=False).head(10)
top.to_csv(config.TABLES / "improve_top10_desirability.csv", index=False)

# energy-minimum inside the probability window (supplementary)
if prob_win.any():
    emin = res[prob_win].sort_values("e_mu").iloc[0]
    out["prob_window_energy_min"] = {k: float(emin[k]) for k in [*config.FACTORS, "p_G", "w_mu", "s_pred", "e_mu",
                                                                  "p_conf"]}

# robustness around the optimum: +/- 1/4 level spacing, all 64 corners
coded_best = design.code(best[config.FACTORS].to_frame().T.astype(float)).iloc[0]
corners = optimize.perturb(coded_best)
cp = optimize.predict(fitted, corners)
cd = optimize.desirability(cp, bounds)
out["robustness"] = {
    "mean_D": float(cd["D"].mean()),
    "corners": int(len(corners)),
    "share_in_window": float(optimize.in_window(cp, bounds.s_max).mean()),
    "min_D": float(cd["D"].min()),
    "min_p_G": float(cp["p_G"].min()),
    "w_range": [float(cp["w_mu"].min()), float(cp["w_mu"].max())],
    "min_p_conf": float(optimize.p_conform(cp, bounds.s_max).min()),
}

# supplementary robust optimum: among the 300 best-D grid points, maximize the mean D over the 64 corners
# (+/- 1/4 level spacing). The worst-case D is 0 for every candidate, so it cannot rank them (improve.md).
cands = res.sort_values("D", ascending=False).head(300)
worst, mean_d = [], []
for _, row in cands.iterrows():
    cc = optimize.perturb(design.code(row[config.FACTORS].to_frame().T.astype(float)).iloc[0])
    dd = optimize.desirability(optimize.predict(fitted, cc), bounds)["D"]
    worst.append(float(dd.min()))
    mean_d.append(float(dd.mean()))
cands = cands.assign(D_worst=worst, D_mean=mean_d)
out["robust_candidates_max_D_worst"] = float(max(worst))
rb = cands.sort_values(["D_mean", "D"], ascending=False).iloc[0]
out["robust_optimum"] = {k: float(rb[k]) for k in [*config.FACTORS, "p_G", "w_mu", "w_mu_gp", "s_pred", "e_mu", "D",
                                                    "D_worst", "D_mean", "p_conf", "p_conf_gp"]}
out["robust_optimum"]["in_window"] = bool(rb["window"])  # type: ignore[index]
out["robust_optimum"]["in_window_gp"] = bool(rb["window_gp"])  # type: ignore[index]

# supplementary consensus point: inside both windows, maximize min(D_rsm, D_gp)
both = res[res["window"] & res["window_gp"]]
if len(both):
    cons = both.assign(D_min=np.minimum(both["D"], both["D_gp"])).sort_values("D_min", ascending=False).iloc[0]
    out["consensus_optimum"] = {k: float(cons[k]) for k in [*config.FACTORS, "p_G", "w_mu", "w_mu_gp", "s_pred", "e_mu",
                                                             "D", "D_gp", "D_min", "p_conf", "p_conf_gp"]}

# window ranges: which factor values appear inside the window
ranges = {}
for f in config.FACTORS:
    vals = res.loc[win, f]
    ranges[f] = {"min": float(vals.min()), "max": float(vals.max()),
                 "share_by_value": {f"{v:g}": float(s) for v, s in res.groupby(f)["window"].mean().items()}}
out["window_ranges"] = ranges
out["window_energy"] = {"min": float(res.loc[win, "e_mu"].min()), "p05": float(res.loc[win, "e_mu"].quantile(0.05)),
                        "p95": float(res.loc[win, "e_mu"].quantile(0.95)), "max": float(res.loc[win, "e_mu"].max())}
# expected number of validation batches inside the window, from the analysis batches only (review finding)
ana_pred = optimize.predict(fitted, design.code(df))
ana_in = optimize.in_window(ana_pred, bounds.s_max)
out["analysis_batches_in_window"] = {"n": int(ana_in.sum()), "share": float(ana_in.mean()),
                                     "expected_in_232_by_batch_share": float(ana_in.mean() * 232),
                                     "expected_in_232_by_grid_share": float(win.mean() * 232)}

# capability at the optimum (predicted): predictive weight SD = parameter + between-batch residual
s_within = float(best["s_pred"])
lsl, usl = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA
mu = float(best["w_mu"])
out["capability_at_optimum"] = {
    "Cpk_within_predicted": float(min(usl - mu, mu - lsl) / (3 * s_within)),
    "sd_between_batch_rsm": float(np.sqrt(fitted.rsm["w_mean"].result.scale)),  # type: ignore[union-attr]
    "note": "within = predicted part-to-part SD at the optimum; between = residual SD of batch means (RSM S)",
}
res.to_csv(config.TABLES / "improve_grid.csv.gz", index=False, compression="gzip")

# ---------------------------------------------------------------- figures
# 1. overlaid contour plot on the two factors with the largest weight effects, others at the optimum
eff_w = models.standardized_effects(models.fit_ols(design.code(gw), gw["w_mean"], fitted.terms["w_mean"]))
main_rank = [t for t in eff_w.index if t in config.QUADRATIC]
fx, fy = main_rank[0], main_rank[1]
n = 81
xs, ys = np.linspace(-1, 1, n), np.linspace(-1, 1, n)
XX, YY = np.meshgrid(xs, ys)
plane = pd.DataFrame({f: np.full(n * n, coded_best[f]) for f in config.FACTORS})
plane[fx], plane[fy] = XX.ravel(), YY.ravel()
pp = optimize.predict(fitted, plane)
pw = optimize.in_window(pp, bounds.s_max).to_numpy().reshape(n, n)
lo_x, hi_x = config.RANGES[fx]
lo_y, hi_y = config.RANGES[fy]
ax_x = xs * (hi_x - lo_x) / 2 + (lo_x + hi_x) / 2
ax_y = ys * (hi_y - lo_y) / 2 + (lo_y + hi_y) / 2
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.contourf(ax_x, ax_y, pw.astype(float), levels=[0.5, 1.5], colors=[plotting.SERIES[2]], alpha=0.25)
c1 = ax.contour(ax_x, ax_y, pp["w_mu"].to_numpy().reshape(n, n),
                levels=[config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT, config.TARGET_WEIGHT + config.DELTA],
                colors=[plotting.SERIES[0]], linestyles=["--", "-", "--"], linewidths=1.2)
ax.clabel(c1, levels=[config.TARGET_WEIGHT], fmt="%.3f g", fontsize=8)  # dashed lines = +/- tolerance
c2 = ax.contour(ax_x, ax_y, pp["p_G"].to_numpy().reshape(n, n), levels=[0.9], colors=[plotting.SERIES[7]],
                linewidths=1.2)
ax.clabel(c2, fmt="P(G)=%.1f", fontsize=8)
c3 = ax.contour(ax_x, ax_y, pp["s_pred"].to_numpy().reshape(n, n), levels=[bounds.s_max], colors=[plotting.SERIES[1]],
                linewidths=1.2)
ax.clabel(c3, fmt="s=%.4f", fontsize=8)
c4 = ax.contour(ax_x, ax_y, pp["e_mu"].to_numpy().reshape(n, n), levels=6, colors=[plotting.NEUTRAL], linewidths=0.7)
ax.clabel(c4, levels=c4.levels[1::2], fmt="%.0f Wh", fontsize=7)  # every other level, to avoid crowding
ax.scatter([best[fx]], [best[fy]], marker="*", s=180, color=plotting.TEXT, zorder=5, clip_on=False)
ax.set_xlabel(f"{config.LABEL_KO[fx]} {fx} ({config.UNITS[fx]})")
ax.set_ylabel(f"{config.LABEL_KO[fy]} {fy} ({config.UNITS[fy]})")
ax.grid(False)
others = ", ".join(f"{f} {best[f]:g}" for f in config.FACTORS if f not in (fx, fy))
pg_grid = pp["p_G"].to_numpy()
red = ("빨강 = P(G) 0.9" if pg_grid.min() < 0.9 < pg_grid.max()
       else f"P(G)는 이 단면 전체가 0.9 {'이상' if pg_grid.min() >= 0.9 else '미만'}(경계선 없음)")
plotting.headline(fig, f"겹친 등고선도: {fx} × {fy}",
                  f"초록 = 운전 창, 파랑 = 무게 목표(실선) ± 0.05 g(점선), {red}, 주황 = 산포 상한, 회색 = 에너지. "
                  f"★ 최적점. 고정: {others}",
                  "운전 창은 무게 목표선을 따라 난 좁은 띠다")  # fmt: skip
plotting.source(fig)
plotting.save(fig, config.FIGURES / "improve_overlaid_contour.png")
out["contour_axes"] = [fx, fy]

# 2. optimizer profile (Minitab response optimizer style): each factor swept, others at the optimum
fig, axes = plt.subplots(4, 6, figsize=(13, 7.6), sharex="col", sharey="row")
rows = [("p_G", "P(G)"), ("w_mu", "무게 (g)"), ("s_pred", "배치 안 SD (g)"), ("e_mu", "에너지 (Wh)")]
for j, f in enumerate(config.FACTORS):
    sweep = pd.DataFrame({g: np.full(61, coded_best[g]) for g in config.FACTORS})
    sweep[f] = np.linspace(-1, 1, 61)
    sp = optimize.predict(fitted, sweep)
    lo, hi = config.RANGES[f]
    xv = sweep[f] * (hi - lo) / 2 + (lo + hi) / 2
    for i, (col, lab) in enumerate(rows):
        ax = axes[i, j]
        ax.plot(xv, sp[col], color=plotting.SERIES[i], lw=1.5)
        ax.axvline(best[f], color=plotting.SERIES[7], lw=0.8)
        if col == "w_mu":
            ax.axhspan(config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA,
                       color=plotting.SERIES[2], alpha=0.15)
        if col == "p_G":
            ax.axhline(0.9, color=plotting.NEUTRAL, lw=0.8, ls="--")
        if col == "s_pred":
            ax.axhline(bounds.s_max, color=plotting.NEUTRAL, lw=0.8, ls="--")
        if j == 0:
            ax.set_ylabel(lab)
        if i == 3:
            ax.set_xlabel(f"{f} ({config.UNITS[f]})")
    axes[0, j].set_title(f"{best[f]:g}", fontsize=9.5, color=plotting.SERIES[7])
fig.tight_layout()
plotting.headline(fig, "반응 최적화 프로파일",
                  "빨간 선 = 최적 조건. 한 인자만 움직이고 나머지는 최적 조건에 고정한 예측",
                  f"최적 조건의 종합 desirability D = {best['D']:.3f}")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "improve_optimizer_profile.png")

# ---------------------------------------------------------------- validation criteria (plan 4.4)
cv = pd.read_csv(config.TABLES / "analyze_cv_regression.csv").set_index("response")
oof_w = np.load(config.TABLES / "analyze_oof_rsm_w_mean.npy")
q90 = models.conformal_quantile(np.abs(oof_w - gw["w_mean"].to_numpy()), 0.10)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=config.ROOT).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], capture_output=True, text=True,
                       cwd=config.ROOT).stdout.strip()
criteria = {
    "written": "2026-12-23",
    "analysis_commit": commit,
    "analysis_code_clean_at_commit": not dirty,
    "note": "Fixed before any validation batch (769-1000) is opened. run_validate.py runs once against this file.",
    "exposure": "Rows 998-1000 were printed once during file inspection (all G, weight means 5.29-5.99 g). "
                "Not used for any analysis choice.",
    "models": {
        "terms": fitted.terms,
        "gp_w_kernel": str(fitted.gp_w.model.kernel_),  # type: ignore[union-attr]
        "logit_C": fitted.logit_C,
        "s_max": bounds.s_max,
        "bounds": bounds.__dict__,
    },
    "window_rule": "p_G >= 0.9 and |w_mu - 5.645| <= 0.05 and exp(ls_mu) <= s_max, predictions at the batch settings",
    "V1": {"metric": "RMSE of w_mean on validation G batches", "threshold": 1.5 * float(cv.loc["w_mean", "rmse_rsm_reduced"]),
           "cv_rmse": float(cv.loc["w_mean", "rmse_rsm_reduced"]), "pass_if": "rmse <= threshold",
           "undecidable_if": "n_G_with_weight < 20"},
    "V2": {"metric": "AUC of P(G) on all validation batches", "threshold": 0.85, "pass_if": "auc >= threshold",
           "undecidable_if": "n_G < 10 or n_notG < 10"},
    "V3": {"metric": "coverage of 95% prediction intervals of w_mean (reduced RSM)", "nominal": 0.95,
           "pass_if": "|coverage - 0.95| <= 2*sqrt(0.95*0.05/n)", "undecidable_if": "n_G_with_weight < 20"},
    "V3b": {"metric": "coverage of 90% conformal intervals (pred +/- q90)", "q90": q90, "nominal": 0.90,
            "pass_if": "|coverage - 0.90| <= 2*sqrt(0.9*0.1/n)", "undecidable_if": "n_G_with_weight < 20",
            "role": "supplementary"},
    "V4": {"metric": "G rate inside vs outside the overlaid-contour window", "test": "Fisher exact, one-sided (inside > outside)",
           "pass_if": "p < 0.05", "undecidable_if": "n_inside < 10 or n_outside < 10"},
    "V1g": {"metric": "RMSE of w_mean on validation G batches, GP model", "role": "supplementary",
            "threshold": 1.5 * float(cv.loc["w_mean", "rmse_gp"]), "cv_rmse": float(cv.loc["w_mean", "rmse_gp"]),
            "pass_if": "rmse <= threshold", "undecidable_if": "n_G_with_weight < 20"},
    "V4g": {"metric": "G rate inside vs outside the window built with the GP weight model", "role": "supplementary",
            "test": "Fisher exact, one-sided (inside > outside)", "pass_if": "p < 0.05",
            "undecidable_if": "n_inside < 10 or n_outside < 10"},
    "V6": {"metric": "share of validation batches inside the RSM window whose measured weight mean is within 5.645 +/- 0.05 "
                     "and label is G", "role": "supplementary, descriptive (no threshold)"},
    "V7": {"metric": "among validation G batches with weight: share with measured weight mean within 5.645 +/- 0.05, "
                     "inside vs outside the RSM window", "role": "supplementary",
           "test": "Fisher exact, one-sided (inside > outside)", "pass_if": "p < 0.05",
           "undecidable_if": "n_inside < 10 or n_outside < 10"},
    "V5": {"metric": "RMSE of energy_clean on validation G batches",
           "threshold": 1.5 * float(cv.loc["energy_clean", "rmse_rsm_reduced"]),
           "cv_rmse": float(cv.loc["energy_clean", "rmse_rsm_reduced"]), "pass_if": "rmse <= threshold",
           "undecidable_if": "n_G_with_energy < 20"},
    "supplementary": ["GP RMSE for w_mean and energy", "results restricted to batches inside the design range",
                      "ln_s RMSE"],
    "data_rules": "Same loader and cleaning rules as the analysis (io.add_derived); energy outlier limit "
                  "recomputed on validation G batches by the same 3x-median rule",
}
if config.VALIDATION_RESULT.exists():  # sealed after the one-shot validation: never rewrite, only compare
    sealed = json.loads(config.CRITERIA.read_text(encoding="utf-8"))
    keys = [k for k in criteria if k.startswith("V") or k == "models"]  # skip commit/date metadata
    same = all(json.dumps(sealed.get(k), sort_keys=True) == json.dumps(json.loads(json.dumps(criteria[k])), sort_keys=True)
               for k in keys)  # fmt: skip
    print("criteria file sealed; recomputed thresholds and models", "match" if same else "DIFFER (sealed file kept)")
else:
    config.CRITERIA.write_text(json.dumps(criteria, indent=2, ensure_ascii=False), encoding="utf-8")
out["criteria"] = {k: v for k, v in criteria.items() if k.startswith("V")}
(config.TABLES / "improve_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
