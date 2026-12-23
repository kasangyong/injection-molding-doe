"""CAD check of the target weight (post-hoc; batches 1-768 only).

The record's CAD file (Parts_geometry.step) holds the two discs and the feeding system of one shot. Each weight
record in Dataset.csv is one shot: two discs plus the feeding system (record 23684263, "Experimental Setup").
Shot weight from geometry = fused CAD volume x density. Density 0.905 g/cm^3 is the distributor value for
SABIC PP 579S; 0.900-0.910 is used as a range because the official datasheet value was not read.

Writes reports/tables/cad_summary.json and reports/figures/cad_target_weight.png.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request

import gmsh
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from doe import config, fit, io, plotting

STEP = config.RAW / "cad" / "Parts_geometry.step"
STEP_URL = "https://zenodo.org/records/20309380/files/Parts_geometry.step?download=1"
STEP_MD5 = "e1540c0196a248d4335723b46a62bfb5"
RHO = 0.905  # g/cm^3, SABIC PP 579S (distributor listing)
RHO_RANGE = (0.900, 0.910)

if not STEP.exists():
    STEP.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(STEP_URL, timeout=60) as resp:
        STEP.write_bytes(resp.read())
assert hashlib.md5(STEP.read_bytes()).hexdigest() == STEP_MD5, "Parts_geometry.step md5 mismatch"

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.occ.importShapes(str(STEP))
gmsh.model.occ.synchronize()
solids = gmsh.model.getEntities(3)
center_y = {t: gmsh.model.occ.getCenterOfMass(3, t)[1] for _, t in solids}
group = {t: ("disc_a" if y > 5 else "disc_b" if y < -5 else "feed") for t, y in center_y.items()}  # feed sits on y = 0


def fused_volume(tags: list[int]) -> float:
    """Volume of the union, so bodies that overlap in the CAD file are counted once (mm^3)."""
    ents = [(3, t) for t in tags]
    out, _ = gmsh.model.occ.fuse(ents[:1], ents[1:], removeObject=False, removeTool=False) if len(ents) > 1 else (ents, None)
    gmsh.model.occ.synchronize()
    return float(sum(gmsh.model.occ.getMass(d, t) for d, t in out))


raw_sum = float(sum(gmsh.model.occ.getMass(3, t) for _, t in solids))
vol = {g: fused_volume([t for t in group if group[t] == g]) for g in ["disc_a", "disc_b", "feed"]}
vol["shot"] = fused_volume([t for _, t in solids])
bbox = {g: gmsh.model.getBoundingBox(3, next(t for t in group if group[t] == g)) for g in ["disc_a"]}

# outline for the figure: surface triangles of each solid, projected on the disc plane (y-z)
gmsh.model.occ.synchronize()
gmsh.option.setNumber("Mesh.MeshSizeMax", 1.5)
gmsh.model.mesh.generate(2)
tris: dict[str, list[np.ndarray]] = {"disc": [], "feed": []}
for _, t in solids:
    key = "feed" if group[t] == "feed" else "disc"
    for _, s in gmsh.model.getBoundary([(3, t)], oriented=False):
        types, _, nodes = gmsh.model.mesh.getElements(2, abs(s))
        for et, nd in zip(types, nodes, strict=True):
            if et != 2:  # 3-node triangles only
                continue
            coords = np.array([gmsh.model.mesh.getNode(int(n))[0] for n in nd]).reshape(-1, 3, 3)
            tris[key].append(coords[:, :, 1:])  # (y, z)
gmsh.finalize()

df = io.load()
g = fit.g_frame(df, "w_mean")
shots = df.loc[df["is_G"] == 1, config.WEIGHT_COLS].to_numpy().ravel()
shots = shots[~np.isnan(shots)]
mass = {k: v / 1000 * RHO for k, v in vol.items()}
shot_lo, shot_hi = (vol["shot"] / 1000 * r for r in RHO_RANGE)
summary = {
    "solids": len(solids),
    "volume_mm3": {**vol, "raw_sum_of_bodies": raw_sum},
    "density_g_cm3": {"nominal": RHO, "range": list(RHO_RANGE)},
    "mass_g": {**mass, "shot_range": [shot_lo, shot_hi]},
    "target_g": config.TARGET_WEIGHT,
    "target_over_cad": config.TARGET_WEIGHT / mass["shot"],
    "implied_density_at_target": config.TARGET_WEIGHT / (vol["shot"] / 1000),
    "extra_volume_at_target_mm3": config.TARGET_WEIGHT / RHO * 1000 - vol["shot"],
    "g_batches": int(len(g)),
    "g_batch_mean_quantiles": {q: float(g["w_mean"].quantile(q)) for q in [0.05, 0.5, 0.95]},
    "share_g_batches_below_cad_mass": float((g["w_mean"] < mass["shot"]).mean()),
    "g_batch_mean_by_ph": {
        str(int(ph)): {"n": int(len(w)), "median": float(w.median()), "q25": float(w.quantile(0.25)),
                       "q75": float(w.quantile(0.75)), "median_minus_cad": float(w.median() - mass["shot"])}
        for ph, w in g.groupby("Ph")["w_mean"]
    },  # fmt: skip
    "g_shots": int(len(shots)),
    "disc_a_bbox_mm": [bbox["disc_a"][i + 3] - bbox["disc_a"][i] for i in range(3)],
}
(config.TABLES / "cad_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

plotting.setup()
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
for key, color, name in [("disc", plotting.SERIES[0], "원판 2개"), ("feed", plotting.SERIES[1], "러너·스프루")]:
    polys = np.concatenate(tris[key])
    ax0.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none", alpha=0.5, label=name))
ax0.autoscale()
ax0.set_aspect("equal")
ax0.grid(False)
ax0.set_xlabel("y (mm)")
ax0.set_ylabel("z (mm)")
ax0.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=2)
ax0.set_title("CAD 형상 (원판 면 투영)", pad=26)

bins = np.arange(np.floor(shots.min() * 20) / 20, shots.max() + 0.05, 0.025)
ax1.hist(g["w_mean"], bins=bins, color=plotting.NEUTRAL, edgecolor="white")
ax1.axvspan(shot_lo, shot_hi, color=plotting.SERIES[1], alpha=0.25, lw=0)
ax1.axvline(mass["shot"], color=plotting.SERIES[1], lw=2)
ax1.axvline(config.TARGET_WEIGHT, color=plotting.TEXT, lw=2, ls="--")
top = ax1.get_ylim()[1]
ax1.text(mass["shot"], top * 0.97, f" CAD × 밀도\n {mass['shot']:.2f} g", color=plotting.TEXT, va="top", fontsize=9)
ax1.text(config.TARGET_WEIGHT, top * 0.97, f" 목표\n {config.TARGET_WEIGHT:.3f} g", color=plotting.TEXT, va="top",
         fontsize=9)  # fmt: skip
ax1.set_xlabel("샷 무게 배치 평균 (g)")
ax1.set_ylabel("G 배치 수")
ax1.set_title(f"G 배치 {len(g)}개의 샷 무게", pad=26)
plotting.headline(fig, "CAD 형상과 G 배치 샷 무게 분포",
                  f"CAD 부피 {vol['shot'] / 1000:.3f} cm³ × PP 밀도 {RHO} g/cm³(범위 {RHO_RANGE[0]}~{RHO_RANGE[1]} 음영). "
                  "무게 1개 = 샷 1회(원판 2개 + 러너·스프루)",
                  f"목표 무게는 CAD 형상 × 밀도보다 {config.TARGET_WEIGHT - mass['shot']:.2f} g 무겁다")  # fmt: skip
plotting.source(fig, "CAD: Parts_geometry.step(같은 레코드). 밀도: SABIC PP 579S 유통사 표기값")
plotting.save(fig, config.FIGURES / "cad_target_weight.png")
print(json.dumps(summary, indent=2, ensure_ascii=False))
