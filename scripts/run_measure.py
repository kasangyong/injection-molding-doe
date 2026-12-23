"""Measure: data checks, measurement resolution, baseline and assumed-spec capability (batches 1-768 only)."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from doe import config, design, io, plotting

plotting.setup()
config.TABLES.mkdir(parents=True, exist_ok=True)
out: dict[str, object] = {}

# ---------------------------------------------------------------- integrity and design
out["md5"] = io.md5()
out["md5_ok"] = out["md5"] == config.DATASET_MD5
out["rows_total"] = io.row_count()
df = io.load()  # analysis batches only
out["rows_analysis"] = len(df)
out["unique_settings"] = design.n_unique_settings(df)
out["full_factorial"] = design.is_full_factorial(df)
levels = design.check_levels(df)
levels.to_csv(config.TABLES / "measure_levels.csv", index=False)
out["levels_match"] = bool(levels["match"].all())

# cycle_time formula
ct_diff = (df["cycle_time"] - (config.CYCLE_CONST + df["tinj"] + df["th"])).abs()
out["cycle_time_max_abs_diff"] = float(ct_diff.max())

# weight_avg vs computed mean
wa_diff = (df["weight_avg"] - df["w_mean"]).abs()
out["weight_avg_max_abs_diff"] = float(wa_diff.max())

# missingness pattern
miss = pd.crosstab(df["label_viability"], df["n_parts"], margins=True)
miss.to_csv(config.TABLES / "measure_missing_parts_by_label.csv")
energy_miss = df.groupby("label_viability")["energy"].apply(lambda s: int(s.isna().sum()))
out["n_parts_by_label"] = {str(k): {str(c): int(v) for c, v in row.items()} for k, row in miss.iterrows()}
out["energy_missing_by_label"] = {str(k): int(v) for k, v in energy_miss.items()}

# ---------------------------------------------------------------- baseline
labels = df["label_viability"].value_counts().reindex(["G", "Y", "R"]).fillna(0).astype(int)
out["label_counts"] = {str(k): int(v) for k, v in labels.items()}
out["G_rate"] = float(labels["G"] / len(df))
g = df[df["label_viability"] == "G"].copy()
out["G_w_mean"] = {
    "mean": float(g["w_mean"].mean()),
    "sd": float(g["w_mean"].std()),
    "min": float(g["w_mean"].min()),
    "p10": float(g["w_mean"].quantile(0.10)),
    "median": float(g["w_mean"].median()),
    "p90": float(g["w_mean"].quantile(0.90)),
    "max": float(g["w_mean"].max()),
}
out["Y_w_mean_median"] = float(df.loc[df["label_viability"] == "Y", "w_mean"].median())
out["n_gross_parts"] = int(df["n_gross_parts"].sum())
out["gross_part_batches"] = df.loc[df["n_gross_parts"] > 0, "batch"].tolist()
out["energy_outlier_batches"] = df.loc[df["energy"].notna() & df["energy_clean"].isna(), "batch"].tolist()
out["energy_by_label"] = {
    str(k): {"n": int(v.count()), "median": float(v.median()), "max": float(v.max())}
    for k, v in df.groupby("label_viability")["energy"]
}
miss_b = df.loc[df["energy"].isna(), "batch"].to_numpy()
runs = np.split(miss_b, np.where(np.diff(miss_b) != 1)[0] + 1)
out["energy_missing_runs_ge5"] = [[int(r[0]), int(r[-1])] for r in runs if len(r) >= 5]
energy = g["energy_clean"].dropna()
out["energy"] = {
    "n": int(len(energy)),
    "mean": float(energy.mean()),
    "p05": float(energy.quantile(0.05)),
    "median": float(energy.median()),
    "p95": float(energy.quantile(0.95)),
}

# ---------------------------------------------------------------- measurement resolution (indirect)
sd = g["w_sd"].dropna()
pooled = float(np.sqrt((g["w_sd"] ** 2 * (g["n_parts"] - 1)).sum() / (g["n_parts"] - 1).sum()))
resolution = 0.001  # g, "milligram resolution" (record)
out["within_sd"] = {
    "pooled": pooled,
    "median": float(sd.median()),
    "p90": float(sd.quantile(0.90)),
    "min": float(sd.min()),
    "n_zero_sd": int((sd == 0).sum()),
}
out["s_max"] = float(sd.median())  # plan 4.3: median within-batch SD of G batches
out["resolution_g"] = resolution
out["resolution_over_pooled_sd"] = resolution / pooled
out["distinct_steps_in_6sd"] = 6 * pooled / resolution

# ---------------------------------------------------------------- capability with an assumed spec
lsl, usl = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA
parts = g[config.WEIGHT_COLS].stack().dropna().astype(float)  # pandas 3 keeps NaN in stack()
mu, s_overall = float(parts.mean()), float(parts.std(ddof=1))
out["capability_design_space"] = {
    "assumed_spec": [lsl, usl],
    "n_parts": int(len(parts)),
    "mean": mu,
    "sd_overall": s_overall,
    "Ppk": float(min(usl - mu, mu - lsl) / (3 * s_overall)),
    "share_parts_in_spec": float(((parts >= lsl) & (parts <= usl)).mean()),
}
# batch-level short-term index: each G batch's own 5 parts (very noisy, n = 5)
g["cpk_batch"] = np.minimum(usl - g["w_mean"], g["w_mean"] - lsl) / (3 * g["w_sd"])
out["batch_cpk"] = {
    "share_ge_1.33": float((g["cpk_batch"] >= 1.33).mean()),
    "share_mean_in_spec": float(((g["w_mean"] >= lsl) & (g["w_mean"] <= usl)).mean()),
    "n_mean_in_spec": int(((g["w_mean"] >= lsl) & (g["w_mean"] <= usl)).sum()),
}
# sensitivity: saturation weight (upper part of the G distribution)
out["saturation_weight_p90"] = out["G_w_mean"]["p90"]  # type: ignore[index]

(config.TABLES / "measure_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------- figures
# 1. label map over Tinj x Pinj (share of G)
rate = df.pivot_table(index="Pinj", columns="Tinj", values="is_G", aggfunc="mean").sort_index(ascending=False)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
im = ax.imshow(rate.to_numpy(), cmap="Greens", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(rate.shape[1]), [f"{c:.0f}" for c in rate.columns])
ax.set_yticks(range(rate.shape[0]), [f"{i:.0f}" for i in rate.index])
ax.grid(False)
for i in range(rate.shape[0]):
    for j in range(rate.shape[1]):
        v = rate.iat[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else plotting.TEXT)
ax.set_xlabel("사출 온도 Tinj (°C)")
ax.set_ylabel("사출 압력 Pinj (bar)")
fig.colorbar(im, ax=ax, shrink=0.8, label="G 비율")
plotting.headline(fig, "성형 가능(G) 비율 지도: Tinj × Pinj",
                  "칸마다 48배치(나머지 4인자 조합)의 G 비율",
                  f"768배치 중 G는 {labels['G']}개({out['G_rate']:.0%}). Pinj 5 bar에서는 0%")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "measure_g_rate_map.png")

# 2. weight distribution of G batches with target
fig, ax = plt.subplots(figsize=(6.8, 3.6))
bins = np.linspace(g["w_mean"].min() - 0.02, g["w_mean"].max() + 0.02, 40)
ax.hist(g["w_mean"], bins=bins, color=plotting.SERIES[0], alpha=0.85, label="G 배치")
ax.axvspan(lsl, usl, color=plotting.SERIES[2], alpha=0.15, label=f"가정 규격 {lsl:.3f}~{usl:.3f} g")
ax.axvline(config.TARGET_WEIGHT, color=plotting.SERIES[2], lw=1.4)
ax.set_xlabel("배치 평균 무게 (g)")
ax.set_ylabel("배치 수")
ax.legend(loc="upper left")
plotting.headline(fig, "G 배치 샷 무게 분포",
                  f"배치 평균. 목표 {config.TARGET_WEIGHT} g(저자 정의) ± 0.05 g(가정 공차)",
                  f"{g['w_mean'].min():.2f}~{g['w_mean'].max():.2f} g로 넓게 퍼져 있다")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "measure_weight_hist.png")

# 3. within-batch SD vs resolution
fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.hist(sd * 1000, bins=40, color=plotting.SERIES[1], alpha=0.85)
ax.axvline(resolution * 1000, color=plotting.TEXT, lw=1.2, ls="--")
ax.text(resolution * 1000, ax.get_ylim()[1] * 0.92, " 저울 분해능 1 mg", fontsize=8.5, color=plotting.TEXT)
ax.set_xlabel("배치 안 5샷 표준편차 (mg)")
ax.set_ylabel("배치 수")
plotting.headline(fig, "배치 안 산포 분포",
                  "G 배치, 5샷 표준편차(샷 = 원판 2개 + 러너). 측정 오차와 샷 간 차이가 섞인 값",
                  f"합동 {pooled * 1000:.1f} mg로 저울 분해능의 {pooled / resolution:.0f}배")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "measure_within_sd.png")

# 4. energy by label
fig, ax = plt.subplots(figsize=(6.8, 3.4))
for lab in ["G", "Y", "R"]:
    vals = df.loc[df["label_viability"] == lab, "energy_clean"].dropna()
    if len(vals):
        ax.hist(vals, bins=30, alpha=0.6, color=plotting.LABEL_COLOR[lab], label=f"{lab} ({len(vals)})")
ax.set_xlabel("배치 에너지 (Wh)")
ax.set_ylabel("배치 수")
ax.legend()
plotting.headline(fig, "라벨별 배치 에너지 분포",
                  "라벨별 배치 에너지(5사이클 합). 기록 오류 1건(268 Wh) 제외",
                  "R 배치는 사출이 되지 않아 에너지가 0에 가깝다")
plotting.source(fig)
plotting.save(fig, config.FIGURES / "measure_energy_hist.png")
