"""Operating characteristics of the registered confirmation criteria (synthetic data, no real runs).

Each simulated day follows the protocol: a day-to-day level shift (SD tau), three startup batches at the start
point, the control.md 2 correction repeated up to three times (|d| > 0.04 g -> move Ph by d / 0.022 bar and run
another round; after the third correction scoring starts as it stands), the day stopped if Ph would leave 5-35 bar, then 5 scored batches at the start point and 5 at the reference point in random
order. The frozen model is replaced by one that is on target at the registered start Ph with the RSM slope 0.022 g/bar;
the true slope can differ (ratio) and the true start weight can sit off target (bias; positive = heavier). A constant
offset between the real frozen model and the truth is absorbed by the day shift in C2, so it does not change C1/C2.
Writes reports/tables/confirmation_oc.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from doe import config, confirm

CRIT = json.loads((config.ROOT / "docs" / "phases" / "confirmation_criteria.json").read_text(encoding="utf-8-sig"))
T = float(CRIT["target_g"])
REF = float(CRIT["points"]["ref"]["historical_mean_g"])
SLOPE = 0.022  # g/bar, model slope used by the correction rule
PH0 = float(CRIT["points"]["start"]["Ph"])
N = 300


def predict(frame: pd.DataFrame) -> np.ndarray:
    is_ref = (frame["Tinj"] == CRIT["points"]["ref"]["Tinj"]).to_numpy()
    return np.where(is_ref, REF, T + SLOPE * (frame["Ph"].to_numpy() - PH0))


def simulate(rng: np.random.Generator, days: int, tau: float, sd: float, ratio: float, bias: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def batch(day: int, shift: float, point: str, role: str, ph: float) -> float:
        base = T + bias + shift + ratio * SLOPE * (ph - PH0) if point == "start" else REF + shift
        w = float(base + rng.normal(0, sd))
        settings = {f: CRIT["points"][point][f] for f in config.FACTORS}
        if point == "start":
            settings["Ph"] = ph
        order = sum(1 for r in rows if r["day"] == day) + 1
        rows.append({"day": day, "order": order, "point": point, "role": role, **settings, "label": "G", "w_mean": w})
        return w

    for day in range(1, days + 1):
        shift = float(rng.normal(0, tau))
        ph, stopped = PH0, False
        for corrections in range(4):  # first round plus up to three corrections, each followed by a new round
            d = float(np.mean([batch(day, shift, "start", "startup", ph) for _ in range(3)])) - T
            if abs(d) <= 0.04 or corrections == 3:  # after the third correction go on to scoring as it stands
                break
            ph = ph - d / SLOPE
            if not 5 <= ph <= 35:
                stopped = True
                break
        if stopped:
            continue
        plan = ["start"] * 5 + ["ref"] * 5
        rng.shuffle(plan)
        for point in plan:
            batch(day, shift, point, "scored", ph)
    return pd.DataFrame(rows)


scenarios = []
for days in (3, 5):
    for tau in (0.0, 0.03, 0.05, 0.07):
        for ratio in (1.0, 0.4):
            scenarios.append({"days": days, "tau": tau, "sd": 0.033, "ratio": ratio, "bias": 0.0})
scenarios += [
    {"days": 5, "tau": 0.0, "sd": 0.066, "ratio": 1.0, "bias": 0.0},
    {"days": 5, "tau": 0.03, "sd": 0.033, "ratio": 1.0, "bias": 0.03},
    {"days": 5, "tau": 0.03, "sd": 0.033, "ratio": 1.0, "bias": 0.07},
    {"days": 5, "tau": 0.03, "sd": 0.033, "ratio": 1.0, "bias": -0.07},
    {"days": 5, "tau": 0.03, "sd": 0.033, "ratio": 1.0, "bias": 0.12},
]
rows = []
for sc in scenarios:
    rng = np.random.default_rng(config.SEED)
    c1 = c2 = ok = ab = und = 0
    for _ in range(N):
        res = confirm.verdicts(simulate(rng, **sc), predict, CRIT)
        c1 += bool(res["C1"]["pass"])
        c2 += bool(res["C2"].get("pass"))
        ok += res["overall"] == "통과"
        ab += bool(res["aborted_days"])
        und += res["overall"] == "판정 불가"
    rows.append({**sc, "C1_pass": c1 / N, "C2_pass": c2 / N, "overall_pass": ok / N,
                 "any_day_stopped": ab / N, "undecidable": und / N})
    print(rows[-1])
pd.DataFrame(rows).to_csv(config.TABLES / "confirmation_oc.csv", index=False)
