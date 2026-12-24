"""Confirmation-experiment verdicts on synthetic run sheets (no real confirmation data exists)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from doe import config, confirm

CRIT = json.loads((config.ROOT / "docs" / "phases" / "confirmation_criteria.json").read_text(encoding="utf-8-sig"))
T = CRIT["target_g"]
REF_HIST = CRIT["points"]["ref"]["historical_mean_g"]
SIGMA = CRIT["C2"]["sigma_batch_mean_g"]


def predict(frame: pd.DataFrame) -> np.ndarray:
    """Synthetic frozen model: right on target at the start point, right on history at the reference point."""
    is_ref = (frame["Tinj"] == CRIT["points"]["ref"]["Tinj"]).to_numpy()
    return np.where(is_ref, REF_HIST, T).astype(float)


def sheet(days: int = 5, run_shift: float = 0.0, start_bias: float = 0.0, sd: float = SIGMA,
          n_start: int = 5, n_ref: int = 5, seed: int = 0) -> pd.DataFrame:
    """run_shift moves both points (day-to-day level); start_bias moves only the start point (interpolation error).
    No Ph correction is simulated, so the scored start batches keep the full offset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for day in range(1, days + 1):
        plan = [("start", "startup")] * 3 + [("start", "scored")] * n_start + [("ref", "scored")] * n_ref
        for order, (point, role) in enumerate(plan, start=1):
            base = T + run_shift + start_bias if point == "start" else REF_HIST + run_shift
            rows.append({"day": day, "order": order, "point": point, "role": role,
                         **{f: CRIT["points"][point][f] for f in config.FACTORS},
                         "label": "G", "w_mean": base + rng.normal(0, sd)})
    return pd.DataFrame(rows)


def test_on_target_and_stable_passes() -> None:
    res = confirm.verdicts(sheet(seed=1), predict, CRIT)
    assert res["C1"]["pass"] is True
    assert res["C2"]["pass"] is True
    assert res["C3"]["cause"] == "이동 없음"
    assert res["overall"] == "통과"


def test_larger_noise_than_registered_fails_c2() -> None:
    res = confirm.verdicts(sheet(sd=0.10, seed=2), predict, CRIT)
    assert res["C2"]["pass"] is False
    assert res["overall"] == "실패"


def test_offset_start_fails_c1_on_day_means() -> None:
    res = confirm.verdicts(sheet(start_bias=0.07, seed=3), predict, CRIT)
    assert res["C1"]["n_days"] == 5
    assert res["C1"]["pass"] is False


def test_run_to_run_shift_is_named() -> None:
    assert confirm.verdicts(sheet(run_shift=0.07, seed=4), predict, CRIT)["C3"]["cause"] == "회차 간 이동"


def test_interpolation_bias_is_named() -> None:
    assert confirm.verdicts(sheet(start_bias=0.07, seed=5), predict, CRIT)["C3"]["cause"] == "보간 편향"


def test_opposite_shifts_are_unclear() -> None:
    res = confirm.verdicts(sheet(run_shift=0.07, start_bias=-0.07, seed=6), predict, CRIT)
    assert res["C3"]["cause"] == "둘 다 또는 불분명"


def test_classify_boundaries() -> None:
    th = CRIT["C3"]["threshold_g"]
    assert confirm.classify(th, th, th) == "이동 없음"  # |s| <= threshold counts as no shift
    assert confirm.classify(float("nan"), 0.0, th) == "판단 불가"


def test_too_few_days_is_undecidable_even_with_enough_batches() -> None:
    res = confirm.verdicts(sheet(days=4, n_start=6, seed=7), predict, CRIT)
    assert res["C2"]["n"] >= CRIT["min_scored_start_G"]  # the batch count alone would be enough
    assert res["overall"] == "판정 불가"


def test_not_g_batches_are_excluded_and_counted() -> None:
    runs = sheet(seed=8)
    idx = runs.index[(runs["point"] == "start") & (runs["role"] == "scored")][:6]
    runs.loc[idx, "label"] = "Y"
    runs.loc[idx, "w_mean"] = np.nan  # a short shot has no meaningful weight
    res = confirm.verdicts(runs, predict, CRIT)
    assert res["n_scored_not_G"]["start"] == 6
    assert res["C2"]["n"] == 19
    assert res["overall"] == "판정 불가"  # 19 < 20 scored start G batches


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("label", "X", "label"),
        ("w_mean", np.nan, "w_mean"),
        ("Ph", 40.0, "Ph must stay"),
        ("Tinj", 190, "Tinj differs"),
    ],
)
def test_bad_sheet_is_rejected(column: str, value: object, message: str) -> None:
    runs = sheet(seed=9)
    runs.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        confirm.verdicts(runs, predict, CRIT)


def test_start_ph_may_be_recentred() -> None:
    runs = sheet(seed=10)
    runs.loc[runs["point"] == "start", "Ph"] = 8.0  # last startup round and scored start batches at the new Ph
    assert confirm.verdicts(runs, predict, CRIT)["overall"] in {"통과", "실패"}  # accepted, not rejected


def test_stopped_day_fails_and_is_not_dropped() -> None:
    runs = sheet(days=6, seed=11)
    runs = runs[~((runs["day"] == 6) & (runs["role"] == "scored"))]  # day 6 stopped after its startup batches
    res = confirm.verdicts(runs, predict, CRIT)
    assert res["aborted_days"] == [6]
    assert res["C1"]["pass"] is False
    assert res["overall"] == "실패"


def test_shift_uses_only_the_last_startup_round() -> None:
    runs = sheet(seed=12)
    first = runs[(runs["day"] == 1) & (runs["role"] == "startup")].copy()
    first["order"] = first["order"] - 100  # an earlier round on day 1, far off and at another Ph
    first["w_mean"] += 0.5
    first["Ph"] = 20.0
    shifts, k = confirm.day_shifts(pd.concat([first, runs]), predict)
    base, _ = confirm.day_shifts(runs, predict)
    assert shifts.loc[1] == pytest.approx(base.loc[1])
    assert k.loc[1] == 3


def _bad(runs: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        confirm.verdicts(runs, predict, CRIT)


def test_startup_must_come_in_rounds_of_three() -> None:
    runs = sheet(seed=13)
    extra = runs[(runs["day"] == 1) & (runs["role"] == "startup")].iloc[[0]].copy()
    extra["order"] = 0
    _bad(pd.concat([extra, runs]), "rounds of 3")


def test_at_most_three_corrections() -> None:
    runs = sheet(seed=17)
    extra = pd.concat([runs[(runs["day"] == 1) & (runs["role"] == "startup")]] * 4).copy()
    extra["order"] = range(-11, 1)
    _bad(pd.concat([extra, runs]), "at most 3 corrections")


def test_last_round_ph_must_match_scored_start() -> None:
    runs = sheet(seed=14)
    runs.loc[(runs["day"] == 1) & (runs["point"] == "start") & (runs["role"] == "scored"), "Ph"] = 25.0
    _bad(runs, "Ph of the last startup round")


def test_last_round_must_share_one_ph() -> None:
    runs = sheet(seed=15)
    idx = runs.index[(runs["day"] == 1) & (runs["role"] == "startup")][0]
    runs.loc[idx, "Ph"] = 12.0
    _bad(runs, "share one Ph")


def test_startup_must_precede_scored() -> None:
    runs = sheet(seed=16)
    idx = runs.index[(runs["day"] == 1) & (runs["role"] == "startup")][0]
    runs.loc[idx, "order"] = 99
    _bad(runs, "come before")
