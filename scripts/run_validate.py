"""Validate: one-shot judgement of the pre-registered criteria on batches 769-1000.

Refuses to run unless the data md5 matches, the criteria file, the source and this script are committed and
unchanged, and refuses to run a second time (unlock file or result file present). A failure after the unlock is
written to reports/validation_result.json as well, so the one-shot rule holds.

``--dry-run`` runs the whole judgement on the analysis batches (1-768) instead, without any guard, unlock or
result file, to check that the script runs to the end. Its numbers mean nothing as a validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from doe import config, design, fit, io, optimize, plotting

GUARDED = ["docs/phases/validation_criteria.json", "src", "scripts/run_validate.py"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=config.ROOT, check=True).stdout


DRY = "--dry-run" in sys.argv


def guard() -> str:
    if config.VALIDATION_RESULT.exists() or config.VALIDATION_UNLOCK.exists():
        sys.exit("already unlocked or judged: the judgement runs only once.")
    if io.md5() != config.DATASET_MD5:
        sys.exit("data md5 does not match the record")
    if not git("ls-files", "docs/phases/validation_criteria.json").strip():
        sys.exit("criteria file is not committed")
    dirty = git("status", "--porcelain", "--", *GUARDED).strip()
    if dirty:
        sys.exit(f"uncommitted changes in guarded paths:\n{dirty}")
    return git("rev-parse", "HEAD").strip()


def fisher_greater(in_hit: int, in_n: int, out_hit: int, out_n: int) -> float:
    table = [[in_hit, in_n - in_hit], [out_hit, out_n - out_hit]]
    return float(stats.fisher_exact(table, alternative="greater").pvalue)


def verdict(ok: bool, undecidable: bool) -> str:
    if undecidable:
        return "판정 불가"
    return "통과" if ok else "실패"


commit = "dry-run" if DRY else guard()
criteria = json.loads(config.CRITERIA.read_text(encoding="utf-8"))

# refit on the analysis batches and check the models are the registered ones
ana = io.load("analysis")
fitted = fit.fit_gp_weight(ana, fit.fit_all(ana))
same = (
    fitted.terms == criteria["models"]["terms"]
    and fitted.logit_C == criteria["models"]["logit_C"]
    and str(fitted.gp_w.model.kernel_) == criteria["models"]["gp_w_kernel"]  # type: ignore[union-attr]
)
if not same:
    sys.exit("refitted models differ from the registered models")
b = criteria["models"]["bounds"]
bounds = optimize.Bounds(**b)
RESULT = config.TABLES / "validate_dry_run.json" if DRY else config.VALIDATION_RESULT
FIG = "validate_dry_run_" if DRY else "validate_"

if DRY:
    val = io.load("analysis")
else:
    config.VALIDATION_UNLOCK.write_text(f"unlocked at commit {commit}\n", encoding="utf-8")
    try:
        val = io.load("validation")
    except Exception:
        with open(RESULT, "x", encoding="utf-8") as fh:
            json.dump({"commit": commit, "failed": traceback.format_exc()}, fh, indent=2)
        raise


def judge(val: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    coded = design.code(val)
    pred = optimize.predict(fitted, coded)
    val = pd.concat([val, pred], axis=1)
    val["in_range"] = (coded.abs() <= 1 + 1e-9).all(axis=1)
    val["window"] = optimize.in_window(pred, bounds.s_max)
    val["window_gp"] = optimize.in_window(optimize.gp_view(pred), bounds.s_max)

    res: dict[str, object] = {"commit": commit, "n_validation": int(len(val)), "n_in_range": int(val["in_range"].sum()),
                              "label_counts": {str(k): int(v) for k, v in val["label_viability"].value_counts().items()},
                              "factor_ranges": {f: [float(val[f].min()), float(val[f].max())] for f in config.FACTORS}}
    gw = val[(val["is_G"] == 1) & val["w_mean"].notna()]
    ge = val[(val["is_G"] == 1) & val["energy_clean"].notna()]
    n_w, n_e = len(gw), len(ge)
    lo, hi = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA

    # V1 RSM weight RMSE
    rmse_w = float(np.sqrt(np.mean((gw["w_mean"] - gw["w_mu"]) ** 2)))
    res["V1"] = {"n": n_w, "rmse": rmse_w, "threshold": criteria["V1"]["threshold"],
                 "verdict": verdict(rmse_w <= criteria["V1"]["threshold"], n_w < 20)}
    # V1g GP weight RMSE (supplementary)
    rmse_g = float(np.sqrt(np.mean((gw["w_mean"] - gw["w_mu_gp"]) ** 2)))
    res["V1g"] = {"n": n_w, "rmse": rmse_g, "threshold": criteria["V1g"]["threshold"],
                  "verdict": verdict(rmse_g <= criteria["V1g"]["threshold"], n_w < 20)}
    # V2 AUC
    n_g, n_ng = int(val["is_G"].sum()), int((val["is_G"] == 0).sum())
    auc = float(roc_auc_score(val["is_G"], val["p_G"])) if min(n_g, n_ng) > 0 else float("nan")
    res["V2"] = {"n_G": n_g, "n_notG": n_ng, "auc": auc, "threshold": 0.85,
                 "verdict": verdict(auc >= 0.85, n_g < 10 or n_ng < 10)}
    # V3 95% prediction interval coverage (t quantile, residual df of the RSM)
    df_resid = float(fitted.rsm["w_mean"].result.df_resid)  # type: ignore[union-attr]
    tq = float(stats.t.ppf(0.975, df_resid))
    cov95 = float(((gw["w_mean"] - gw["w_mu"]).abs() <= tq * gw["w_psd"]).mean()) if n_w else float("nan")
    tol95 = 2 * np.sqrt(0.95 * 0.05 / max(n_w, 1))
    res["V3"] = {"n": n_w, "coverage": cov95, "band": [0.95 - tol95, 0.95 + tol95],
                 "verdict": verdict(abs(cov95 - 0.95) <= tol95, n_w < 20)}
    # V3b conformal 90%
    q90 = criteria["V3b"]["q90"]
    cov90 = float(((gw["w_mean"] - gw["w_mu"]).abs() <= q90).mean()) if n_w else float("nan")
    tol90 = 2 * np.sqrt(0.9 * 0.1 / max(n_w, 1))
    res["V3b"] = {"n": n_w, "coverage": cov90, "band": [0.90 - tol90, 0.90 + tol90],
                  "verdict": verdict(abs(cov90 - 0.90) <= tol90, n_w < 20)}


    def window_test(col: str) -> dict[str, object]:
        inside, outside = val[val[col]], val[~val[col]]
        p = fisher_greater(int(inside["is_G"].sum()), len(inside), int(outside["is_G"].sum()), len(outside))
        return {"n_inside": len(inside), "n_outside": len(outside),
                "G_rate_inside": float(inside["is_G"].mean()) if len(inside) else float("nan"),
                "G_rate_outside": float(outside["is_G"].mean()) if len(outside) else float("nan"),
                "p": p, "verdict": verdict(p < 0.05, len(inside) < 10 or len(outside) < 10)}


    res["V4"] = window_test("window")
    res["V4g"] = window_test("window_gp")
    # V5 energy RMSE
    rmse_e = float(np.sqrt(np.mean((ge["energy_clean"] - ge["e_mu"]) ** 2)))
    res["V5"] = {"n": n_e, "rmse": rmse_e, "threshold": criteria["V5"]["threshold"],
                 "verdict": verdict(rmse_e <= criteria["V5"]["threshold"], n_e < 20)}
    # V6 descriptive: inside the RSM window, measured G and weight in spec
    ins = val[val["window"]]
    ok6 = (ins["is_G"] == 1) & ins["w_mean"].between(lo, hi)
    res["V6"] = {"n_inside": len(ins), "n_G_and_in_spec": int(ok6.sum()),
                 "share": float(ok6.mean()) if len(ins) else float("nan")}
    # V7 weight conformance inside vs outside, G batches only
    spec = gw["w_mean"].between(lo, hi)
    gin, gout = gw[gw["window"]], gw[~gw["window"]]
    p7 = fisher_greater(int(spec[gw["window"]].sum()), len(gin), int(spec[~gw["window"]].sum()), len(gout))
    res["V7"] = {"n_inside": len(gin), "n_outside": len(gout),
                 "in_spec_inside": float(spec[gw["window"]].mean()) if len(gin) else float("nan"),
                 "in_spec_outside": float(spec[~gw["window"]].mean()) if len(gout) else float("nan"),
                 "p": p7, "verdict": verdict(p7 < 0.05, len(gin) < 10 or len(gout) < 10)}

    # supplementary
    gs = val[(val["is_G"] == 1) & val["ln_s"].notna()]
    res["supp_ln_s_rmse"] = float(np.sqrt(np.mean((gs["ln_s"] - gs["ls_mu"]) ** 2)))
    gwr = gw[gw["in_range"]]
    res["supp_in_range"] = {
        "n_G_weight": len(gwr),
        "rmse_rsm": float(np.sqrt(np.mean((gwr["w_mean"] - gwr["w_mu"]) ** 2))) if len(gwr) else float("nan"),
        "rmse_gp": float(np.sqrt(np.mean((gwr["w_mean"] - gwr["w_mu_gp"]) ** 2))) if len(gwr) else float("nan"),
    }
    res["supp_weight_bias_rsm"] = float((gw["w_mean"] - gw["w_mu"]).mean())
    res["supp_weight_bias_gp"] = float((gw["w_mean"] - gw["w_mu_gp"]).mean())
    res["supp_n_gross_parts"] = int(val["n_gross_parts"].sum())
    res["supp_energy_outliers"] = int((val["energy"].notna() & val["energy_clean"].isna()).sum())

    return res, val


try:
    res, val = judge(val)
except Exception:
    with open(RESULT, "x" if not DRY else "w", encoding="utf-8") as fh:
        json.dump({"commit": commit, "failed": traceback.format_exc()}, fh, indent=2)
    raise
with open(RESULT, "w" if DRY else "x", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2, ensure_ascii=False)
val.to_csv(config.TABLES / f"{FIG}predictions.csv", index=False)
print(json.dumps(res, indent=1, ensure_ascii=False))

# ---------------------------------------------------------------- figures
plotting.setup()
gw = val[(val["is_G"] == 1) & val["w_mean"].notna()]
n_w = len(gw)
rmse_w, rmse_g = res["V1"]["rmse"], res["V1g"]["rmse"]  # type: ignore[index]
lo, hi = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, col, name, r in [(axes[0], "w_mu", "축소 RSM (주 모형)", rmse_w), (axes[1], "w_mu_gp", "GP (보조)", rmse_g)]:
    ax.scatter(gw[col], gw["w_mean"], s=14, color=plotting.SERIES[0], alpha=0.75)
    lims = [min(gw[col].min(), gw["w_mean"].min()) - 0.05, max(gw[col].max(), gw["w_mean"].max()) + 0.05]
    ax.plot(lims, lims, color=plotting.TEXT_2, lw=0.9)
    ax.axhspan(lo, hi, color=plotting.SERIES[2], alpha=0.12)
    ax.set_title(f"{name}: RMSE {r:.4f} g", fontsize=10)
    ax.set_xlabel("예측 무게 (g)")
axes[0].set_ylabel("실제 무게 (g)")
fig.tight_layout()
plotting.headline(fig, f"검증 G 배치 {n_w}개: 무게 예측 대 실제",
                  "769~1000배치(처음 보는 조건). 초록 띠 = 목표 5.645 ± 0.05 g(가정)")
plotting.source(fig)
plotting.save(fig, config.FIGURES / f"{FIG}weight_pred.png")

fig, ax = plt.subplots(figsize=(7, 4.6))
for lab in ["G", "Y", "R"]:
    sub = val[val["label_viability"] == lab]
    ax.scatter(sub["Tinj"], sub["Pinj"], s=np.where(sub["window"], 46, 16), color=plotting.LABEL_COLOR[lab],
               edgecolor=np.where(sub["window"], plotting.TEXT, "none"), linewidth=0.8, label=lab, alpha=0.85)
ax.set_xlabel("사출 온도 Tinj (°C)")
ax.set_ylabel("사출 압력 Pinj (bar)")
ax.legend(title="실제 라벨")
v4 = res["V4"]
plotting.headline(fig, f"검증 배치 232개: 창 안 G 비율 {v4['G_rate_inside']:.0%} 대 창 밖 {v4['G_rate_outside']:.0%}",  # type: ignore[index]
                  "테두리 큰 점 = 사전 등록한 운전 창 안. 색 = 실제 라벨")
plotting.source(fig)
plotting.save(fig, config.FIGURES / f"{FIG}window.png")
