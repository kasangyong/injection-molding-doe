"""Verdicts of the pre-registered confirmation experiment (docs/phases/confirmation-protocol.md).

Pure functions of the run sheet and a frozen weight predictor, so they can be tested on synthetic data before any
real run exists. Criteria and constants come from docs/phases/confirmation_criteria.json.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from doe import config

Z95 = 1.959963984540054
COLUMNS = ["day", "order", "point", "role", *config.FACTORS, "label", "w_mean"]
Predictor = Callable[[pd.DataFrame], np.ndarray]  # settings -> predicted batch-mean weight


def check_sheet(runs: pd.DataFrame, crit: dict[str, Any]) -> list[str]:
    """Problems that make the sheet unusable; empty when it follows the protocol."""
    problems = [f"missing column {c}" for c in COLUMNS if c not in runs.columns]
    if problems:
        return problems
    if not set(runs["point"]).issubset({"start", "ref"}):
        problems.append("point must be start or ref")
    if not set(runs["role"]).issubset({"startup", "scored"}):
        problems.append("role must be startup or scored")
    if not set(runs["label"]).issubset({"G", "Y", "R"}):
        problems.append("label must be G, Y or R")
    if ((runs["point"] == "ref") & (runs["role"] == "startup")).any():
        problems.append("startup batches are run at the start point only")
    if runs.duplicated(["day", "order"]).any():
        problems.append("day + order must be unique")
    if runs.loc[runs["label"] == "G", "w_mean"].isna().any():
        problems.append("every G batch needs w_mean")
    lo, hi = config.RANGES["Ph"]
    if not runs["Ph"].between(lo, hi).all():
        problems.append(f"Ph must stay within the design range {lo}-{hi} bar")
    for day, d in runs.groupby("day"):
        st = d[d["role"] == "startup"].sort_values("order")
        sc = d[d["role"] == "scored"]
        if len(st) == 0 or len(st) % 3:
            problems.append(f"day {day}: startup batches come in rounds of 3")
            continue
        if len(st) > 12:
            problems.append(f"day {day}: at most 3 corrections (4 startup rounds)")
        last_ph = st["Ph"].iloc[-3:]
        if not np.isclose(last_ph, last_ph.iloc[0]).all():
            problems.append(f"day {day}: the last startup round must share one Ph")
        sc_start = sc[sc["point"] == "start"]
        if len(sc_start) and not np.isclose(sc_start["Ph"], last_ph.iloc[0]).all():
            problems.append(f"day {day}: scored start batches must use the Ph of the last startup round")
        if len(sc) and st["order"].max() > sc["order"].min():
            problems.append(f"day {day}: all startup batches come before the scored batches")
    for point in ["start", "ref"]:
        rows = runs[runs["point"] == point]
        fixed = [f for f in config.FACTORS if not (point == "start" and f == "Ph")]  # start Ph may be re-centred
        for f in fixed:
            if not np.isclose(rows[f].astype(float), float(crit["points"][point][f])).all():
                problems.append(f"{point}: {f} differs from the registered setting")
    return problems


def day_shifts(runs: pd.DataFrame, predict: Predictor) -> tuple[pd.Series, pd.Series]:
    """Per day: mean residual (observed - frozen prediction) of the G batches in the last startup round, and their
    count. Only the last round is used: earlier rounds ran at a different Ph, so a wrong model slope would bias the
    day's shift if they were mixed in."""
    st = runs[runs["role"] == "startup"].sort_values(["day", "order"])
    last = st.groupby("day", group_keys=False).tail(3)  # one round = 3 batches (protocol 3)
    last = last[last["label"] == "G"]
    resid = last["w_mean"].to_numpy() - predict(last)
    grp = pd.Series(resid, index=last.index).groupby(last["day"])
    return grp.mean(), grp.size()


def tost_days(day_means: np.ndarray, margin: float) -> dict[str, Any]:
    """TOST at alpha 0.05 on day means (the day is the unit: batches of one day share that day's correction)."""
    n = len(day_means)
    if n < 2:
        return {"mean_offset_g": float(np.mean(day_means)) if n else float("nan"), "ci90": [float("nan")] * 2,
                "n_days": n, "pass": None}
    half = float(stats.t.ppf(0.95, n - 1) * day_means.std(ddof=1) / np.sqrt(n))
    m = float(day_means.mean())
    return {"mean_offset_g": m, "ci90": [m - half, m + half], "n_days": n,
            "pass": bool(-margin < m - half and m + half < margin)}


def classify(s_on: float, s_off: float, th: float) -> str:
    if np.isnan(s_on) or np.isnan(s_off):
        return "판단 불가"
    if abs(s_on) > th and abs(s_off - s_on) <= th:
        return "회차 간 이동"
    if abs(s_on) <= th and abs(s_off) > th:
        return "보간 편향"
    if abs(s_on) <= th and abs(s_off) <= th:
        return "이동 없음"
    return "둘 다 또는 불분명"


def verdicts(runs: pd.DataFrame, predict: Predictor, crit: dict[str, Any]) -> dict[str, Any]:
    problems = check_sheet(runs, crit)
    if problems:
        raise ValueError("; ".join(problems))
    T = float(crit["target_g"])
    sigma = float(crit["C2"]["sigma_batch_mean_g"])
    shifts, k_day = day_shifts(runs, predict)
    scored = runs[runs["role"] == "scored"]
    g = scored[scored["label"] == "G"]
    start, ref = g[g["point"] == "start"], g[g["point"] == "ref"]
    days = sorted(runs["day"].unique())
    # a day with startup batches only was stopped because the correction needed Ph outside 5-35 bar (protocol 3)
    aborted = sorted(set(days) - set(scored["day"]))
    run_days = [d for d in days if d not in aborted]
    out: dict[str, Any] = {
        "days": len(days),
        "aborted_days": [int(d) for d in aborted],
        "n_scored": int(len(scored)),
        "n_scored_not_G": {p: int(((scored["point"] == p) & (scored["label"] != "G")).sum()) for p in ["start", "ref"]},
        "day_shift_g": {str(k): float(v) for k, v in shifts.items()},
    }
    days_ok = set(run_days) <= set(shifts.index) and set(run_days) <= set(start["day"])  # every run day has both
    undecidable = len(days) < int(crit["min_days"]) or len(start) < int(crit["min_scored_start_G"]) or not days_ok

    # C1: after the startup correction the start point sits within +/- margin of target, judged on day means
    day_means = (start["w_mean"] - T).groupby(start["day"]).mean().to_numpy()
    out["C1"] = tost_days(day_means, float(crit["C1"]["margin_g"]))

    # C2: next-batch interval from the day's correction and the same-setting SD (control-plan assumption)
    n = len(start)
    if n:
        pred = predict(start) + start["day"].map(shifts).to_numpy()
        half = Z95 * sigma * np.sqrt(1 + 1 / start["day"].map(k_day).to_numpy())
        cov = float(np.mean(np.abs(start["w_mean"].to_numpy() - pred) <= half))
        band = 2 * np.sqrt(0.95 * 0.05 / n)
        out["C2"] = {"coverage": cov, "band": [0.95 - band, 0.95 + band], "n": n, "pass": bool(abs(cov - 0.95) <= band)}
    else:
        out["C2"] = {"coverage": float("nan"), "n": 0, "pass": None}

    # C3 (diagnostic): shift of this run at the on-level point (vs its own history) and at the start point (vs model)
    run_shifts = shifts[shifts.index.isin(run_days)]  # same days as the reference batches
    s_off = float(run_shifts.mean()) if len(run_shifts) else float("nan")
    s_on = float(ref["w_mean"].mean() - float(crit["points"]["ref"]["historical_mean_g"])) if len(ref) else float("nan")
    out["C3"] = {"shift_start_vs_model_g": s_off, "shift_ref_vs_history_g": s_on, "n_ref": int(len(ref)),
                 "cause": classify(s_on, s_off, float(crit["C3"]["threshold_g"]))}

    # C4 (descriptive): Ppk of the start-point batch means against the assumed tolerance
    tol = float(crit["tolerance_g"])
    if n >= 2:
        s, m = float(start["w_mean"].std(ddof=1)), float(start["w_mean"].mean())
        out["C4"] = {"ppk_batch_mean": min(T + tol - m, m - (T - tol)) / (3 * s), "sd_g": s}

    out["undecidable"] = bool(undecidable)
    if aborted:  # the correction could not bring the weight into range: a failure of what C1 tests, never dropped
        out["C1"]["pass"] = False
        out["overall"] = "실패"
    elif undecidable:
        out["overall"] = "판정 불가"
    else:
        out["overall"] = "통과" if out["C1"]["pass"] and out["C2"]["pass"] else "실패"
    return out
