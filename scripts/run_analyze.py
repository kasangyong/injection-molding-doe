"""Analyze: factorial ANOVA, RSM with hierarchical backward elimination, residuals, viability model.

Batches 1-768 only. Outputs reports/tables/analyze_*.csv|json and reports/figures/analyze_*.png.
"""

from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from doe import config, design, fit, io, models, plotting

warnings.filterwarnings("ignore", category=RuntimeWarning)
plotting.setup()
config.TABLES.mkdir(parents=True, exist_ok=True)
df = io.load()
summary: dict[str, object] = {}

# ---------------------------------------------------------------- 1. categorical ANOVA (Minitab general full factorial)
for resp in fit.RESPONSES:
    frame = fit.g_frame(df, resp)
    table = models.anova_categorical(frame, resp)
    table.to_csv(config.TABLES / f"analyze_anova_{resp}.csv")
    top = table.drop(index="Residual").sort_values("partial_eta2", ascending=False)
    summary[f"anova_{resp}"] = {
        "n": int(len(frame)),
        "df_resid": float(table.loc["Residual", "df"]),
        "top_terms": [
            {"term": t, "df": float(r["df"]), "F": float(r["F"]), "partial_eta2": float(r["partial_eta2"]),
             "p_holm": float(r["p_holm"])}
            for t, r in top.head(8).iterrows()
        ],
        "n_terms_p_holm_lt_0.05": int((top["p_holm"] < 0.05).sum()),
        "n_terms": int(len(top)),
    }

# ---------------------------------------------------------------- 2. RSM full model, standardized effects, reduction
full_terms = design.rsm_terms()
fitted = fit.fit_all(df)
for resp, label in fit.RESPONSES.items():
    frame = fit.g_frame(df, resp)
    coded = design.code(frame)
    full = models.fit_ols(coded, frame[resp], full_terms)
    eff = models.standardized_effects(full)
    eff.to_csv(config.TABLES / f"analyze_rsm_full_effects_{resp}.csv")
    reduced = models.fit_ols(coded, frame[resp], fitted.terms[resp])
    red_eff = models.standardized_effects(reduced)
    red_eff.to_csv(config.TABLES / f"analyze_rsm_reduced_{resp}.csv")
    summary[f"rsm_{resp}"] = {
        "full": models.model_summary(full),
        "reduced": models.model_summary(reduced),
        "kept_terms": fitted.terms[resp],
        "dropped_terms": [t for t in full_terms if t not in fitted.terms[resp]],
        "reduced_coef": {k: float(v) for k, v in reduced.params.items()},
    }

    # Pareto of standardized effects (full model), Minitab style with the t critical line
    tcrit = float(stats.t.ppf(0.975, full.df_resid))
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    e = eff.sort_values("abs_t")
    colors = [plotting.SERIES[0] if v > tcrit else plotting.LIGHT for v in e["abs_t"]]
    ax.barh(range(len(e)), e["abs_t"], color=colors)
    ax.set_yticks(range(len(e)), e.index)
    ax.axvline(tcrit, color=plotting.SERIES[7], lw=1.1, ls="--")
    ax.text(tcrit, -1.2, f" t = {tcrit:.2f}", color=plotting.SERIES[7], fontsize=8.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("|표준화 효과| (t 값)")
    top3 = ", ".join(eff.index[:3])
    n_sig = int((eff["abs_t"] > tcrit).sum())
    plotting.headline(fig, f"표준화 효과의 파레토 차트: {label}",
                      f"전체 2차 모형 25항, G 배치, 코딩 단위. 빨간 점선 = 유의 기준 t = {tcrit:.2f}",
                      f"가장 큰 효과는 {top3}. 기준선을 넘는 항 {n_sig}개")  # fmt: skip
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / f"analyze_pareto_{resp}.png")

    # residual 4-in-1 of the reduced model
    resid = reduced.resid
    fv = reduced.fittedvalues
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4))
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axes[0, 0].scatter(osr, osm, s=8, color=plotting.SERIES[0], alpha=0.7)
    xs = np.array([osr.min(), osr.max()])
    axes[0, 0].plot(xs, (xs - intercept) / slope, color=plotting.SERIES[7], lw=1)
    axes[0, 0].set_title("정규 확률도", fontsize=10)
    axes[0, 0].set_xlabel("잔차")
    axes[0, 0].set_ylabel("정규 분위수")
    axes[0, 1].scatter(fv, resid, s=8, color=plotting.SERIES[0], alpha=0.7)
    axes[0, 1].axhline(0, color=plotting.TEXT_2, lw=0.8)
    axes[0, 1].set_title("적합값 대 잔차", fontsize=10)
    axes[0, 1].set_xlabel("적합값")
    axes[1, 0].hist(resid, bins=30, color=plotting.SERIES[0], alpha=0.85)
    axes[1, 0].set_title("히스토그램", fontsize=10)
    axes[1, 0].set_xlabel("잔차")
    axes[1, 1].plot(frame["batch"], resid, color=plotting.SERIES[0], lw=0.6, marker="o", ms=2)
    axes[1, 1].axhline(0, color=plotting.TEXT_2, lw=0.8)
    axes[1, 1].set_title("배치 번호 대 잔차", fontsize=10)
    axes[1, 1].set_xlabel("배치 번호 (실행 순서인지 알 수 없음)")
    fig.tight_layout()
    s = models.model_summary(reduced)
    n_out = int((np.abs(resid) > 3 * s["S"]).sum())
    plotting.headline(fig, f"잔차 그림: {label} 축소 모형", f"G 배치 {s['n']}개, {s['terms']}항",
                      f"S = {s['S']:.4g}, R² = {s['R2']:.1%}, 예측 R² = {s['R2_pred']:.1%}. |잔차| > 3S인 배치 {n_out}개")  # fmt: skip
    plotting.source(fig)
    plotting.save(fig, config.FIGURES / f"analyze_resid_{resp}.png")
    summary[f"resid_{resp}"] = {
        "shapiro_p": float(stats.shapiro(resid).pvalue),
        "skew": float(stats.skew(resid)),
        "kurtosis_excess": float(stats.kurtosis(resid)),
        "max_abs_std_resid": float(np.max(np.abs(reduced.get_influence().resid_studentized_internal))),
    }

# residual correlation between weight and ln(s) (plan 4.3 independence assumption)
both = df[(df["is_G"] == 1) & df["w_mean"].notna() & df["ln_s"].notna()]
cb = design.code(both).to_numpy()
r_w = both["w_mean"].to_numpy() - fitted.rsm["w_mean"].predict(cb)
r_s = both["ln_s"].to_numpy() - fitted.rsm["ln_s"].predict(cb)
summary["resid_corr_w_lns"] = float(np.corrcoef(r_w, r_s)[0, 1])

# ---------------------------------------------------------------- 3. main effects and interaction plots (Minitab style)
fig, axes = plt.subplots(3, 6, figsize=(13, 7.2), sharey="row")
rows = [("is_G", "P(G)", df), ("w_mean", "무게 평균 (g)", fit.g_frame(df, "w_mean")),
        ("energy_clean", "에너지 (Wh)", fit.g_frame(df, "energy_clean"))]
for i, (col, lab, frame) in enumerate(rows):
    grand = frame[col].mean()
    for j, f in enumerate(config.FACTORS):
        m = frame.groupby(f)[col].mean()
        ax = axes[i, j]
        ax.plot(m.index, m.to_numpy(), marker="o", color=plotting.SERIES[i], lw=1.6, ms=4)
        ax.axhline(grand, color=plotting.NEUTRAL, lw=0.8, ls="--")
        if i == 2:
            ax.set_xlabel(f"{f} ({config.UNITS[f]})")
        if j == 0:
            ax.set_ylabel(lab)
        if col == "w_mean":
            ax.axhline(config.TARGET_WEIGHT, color=plotting.SERIES[2], lw=0.9)
fig.tight_layout()
plotting.headline(fig, "주효과도",
                  "수준별 평균(1행 768배치, 2~3행 G 배치). 점선 = 전체 평균, 초록 실선 = 목표 무게 5.645 g",
                  "성형 가능성은 Pinj, 무게는 Ph·Tinj·tinj, 에너지는 Tinj가 좌우한다")
plotting.source(fig, "G 배치는 불균형(예: Pinj 5 bar에는 G가 없다)이라 2~3행의 수준 평균에는 다른 인자의 효과가 섞인다")
plotting.save(fig, config.FIGURES / "analyze_main_effects.png")

# interaction plot for the two largest 2FI in weight ANOVA
an_w = models.anova_categorical(fit.g_frame(df, "w_mean"), "w_mean").drop(index="Residual")
inter = an_w[an_w.index.str.contains(":")].sort_values("partial_eta2", ascending=False).head(4)
gw = fit.g_frame(df, "w_mean")
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, term in zip(axes, inter.index, strict=True):
    a, b = term.split(":")
    m = gw.groupby([a, b])["w_mean"].mean().unstack(b)
    for k, lev in enumerate(m.columns):
        ax.plot(m.index, m[lev], marker="o", ms=4, color=plotting.SERIES[k], label=f"{b} = {lev:g}")
    ax.axhline(config.TARGET_WEIGHT, color=plotting.SERIES[2], lw=0.8, ls=":")
    ax.set_xlabel(f"{a} ({config.UNITS[a]})")
    ax.set_title(f"{a} × {b}  (편 η² {inter.loc[term, 'partial_eta2']:.2f})", fontsize=9.5)
    ax.legend(fontsize=7.5)
axes[0].set_ylabel("무게 평균 (g)")
fig.tight_layout()
top_i = inter.index[0]
plotting.headline(fig, "교호작용도: 무게 (편 η² 상위 4개)", "G 배치 셀 평균. 편 η²는 범주형 ANOVA 기준. 초록 점선 = 목표 무게",
                  f"가장 큰 교호작용은 {top_i.replace(':', ' × ')} (편 η² {inter.loc[top_i, 'partial_eta2']:.2f})")  # fmt: skip
plotting.source(fig)
plotting.save(fig, config.FIGURES / "analyze_interactions_w_mean.png")
summary["top_interactions_w_mean"] = inter.index.tolist()

# ---------------------------------------------------------------- 4. RSM vs GP by 10-fold CV
cv_rows = []
for resp in fit.RESPONSES:
    frame = fit.g_frame(df, resp)
    X, y = fit.X_of(frame), frame[resp].to_numpy()
    terms = fitted.terms[resp]
    r_rsm = models.cv_regression(lambda terms=terms: models.RSM(terms), X, y)
    r_full = models.cv_regression(lambda: models.RSM(), X, y)
    r_gp = models.cv_regression(models.GPR, X, y)
    cv_rows.append({"response": resp, "n": len(y), "rmse_rsm_reduced": r_rsm.rmse, "rmse_rsm_full": r_full.rmse,
                    "rmse_gp": r_gp.rmse, "sd_y": float(y.std(ddof=1)),
                    "choice_rule": models.choose_regressor(r_rsm.rmse, r_gp.rmse)})
    np.save(config.TABLES / f"analyze_oof_rsm_{resp}.npy", r_rsm.oof)
cv = pd.DataFrame(cv_rows)
cv.to_csv(config.TABLES / "analyze_cv_regression.csv", index=False)
summary["cv_regression"] = cv.to_dict(orient="records")

# ---------------------------------------------------------------- 5. viability
X, y = fit.X_of(df), df["is_G"].to_numpy()
C, ctable = fit.choose_C(X, y)
ctable.to_csv(config.TABLES / "analyze_logit_C.csv", index=False)
logit_cv = models.cv_classifier(lambda: models.PenalizedLogit(C=C), X, y)
gpc_cv = models.cv_classifier(models.GPC, X, y)
summary["viability"] = {
    "C": C,
    "logit_cv_log_loss": logit_cv.log_loss,
    "logit_cv_auc": logit_cv.auc,
    "gpc_cv_log_loss": gpc_cv.log_loss,
    "gpc_cv_auc": gpc_cv.auc,
    "logit_cv_accuracy@0.5": float(((logit_cv.oof >= 0.5) == y).mean()),
}
coef = pd.Series(fitted.logit.model.coef_[0], index=fitted.logit.terms).sort_values(key=np.abs, ascending=False)  # type: ignore[union-attr]
coef.to_csv(config.TABLES / "analyze_logit_coef.csv")
summary["viability"]["top_coef"] = {k: float(v) for k, v in coef.head(8).items()}  # type: ignore[index]

# ordinal logit (G > Y > R) on linear terms, supplementary; may fail under separation
try:
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    om = OrderedModel(df["label_ord"].to_numpy(), design.code(df), distr="logit").fit(method="bfgs", disp=False,
                                                                                       maxiter=2000)
    summary["ordinal_linear"] = {
        "converged": bool(om.mle_retvals.get("converged", False)),
        "coef": {k: float(v) for k, v in om.params.items()},
        "pseudo_r2": float(om.prsquared),
    }
except Exception as exc:  # noqa: BLE001 - report the failure, do not hide it
    summary["ordinal_linear"] = {"error": repr(exc)}

# Y batches: where do the short shots sit?
summary["Y_by_Pinj_Tinj"] = {
    f"{k[0]}|{k[1]}": int(v) for k, v in df[df["label_viability"] == "Y"].groupby(["Tinj", "Pinj"]).size().items()
}

(config.TABLES / "analyze_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=1, ensure_ascii=False))
