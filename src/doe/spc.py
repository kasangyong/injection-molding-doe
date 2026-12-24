"""Shop-floor rules from the control plan (docs/phases/control.md): I-MR limits, run tests,
capability and the startup holding-pressure adjustment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from doe import config

D2 = 1.128  # moving range of 2, unbiasing constant
D4 = 3.267  # upper limit factor of the MR chart, n = 2
PROVISIONAL_SIGMA = 0.033  # g, SD of batch means at fixed settings (pure error, analyze.md section 6)
MIN_POINTS = 25  # batches needed before limits are computed from the data (control.md section 4)
ADJ_THRESHOLD = 0.04  # g, startup adjustment trigger on the 3-batch mean (control.md section 2)
PH_SLOPE = 0.022  # g/bar, steeper of the two model slopes at the start point (RSM)
PH_RANGE = config.RANGES["Ph"]


@dataclass
class IMRLimits:
    center: float
    sigma: float
    ucl: float
    lcl: float
    mr_bar: float
    mr_ucl: float
    provisional: bool  # True: target +/- 3 x pure-error SD, not yet estimated from the data


def moving_range(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.r_[np.nan, np.abs(np.diff(x))]


def imr_limits(
    x: np.ndarray,
    target: float = config.TARGET_WEIGHT,
    provisional_sigma: float = PROVISIONAL_SIGMA,
    min_points: int = MIN_POINTS,
) -> IMRLimits:
    """Provisional limits around the target until min_points batches exist; then limits from the first
    min_points batches, frozen so that later shifts do not widen them (control.md section 4)."""
    x = np.asarray(x, dtype=float)
    if len(x) < min_points:
        center, sigma, provisional = target, provisional_sigma, True
        mr_bar = D2 * sigma
    else:
        base = x[:min_points]
        mr_bar = float(np.nanmean(moving_range(base)))
        center, sigma, provisional = float(base.mean()), mr_bar / D2, False
    return IMRLimits(center, sigma, center + 3 * sigma, center - 3 * sigma, mr_bar, D4 * mr_bar, provisional)


def _run(mask: np.ndarray, length: int) -> np.ndarray:
    """True at i when mask[i-length+1 .. i] are all True."""
    out = np.zeros(len(mask), dtype=bool)
    count = 0
    for i, m in enumerate(mask):
        count = count + 1 if m else 0
        out[i] = count >= length
    return out


def run_tests(x: np.ndarray, lim: IMRLimits) -> pd.DataFrame:
    """Minitab tests 1-3 on the I chart and the MR limit, one row per point."""
    x = np.asarray(x, dtype=float)
    mr = moving_range(x)
    step = np.r_[0.0, np.diff(x)]
    return pd.DataFrame(
        {
            "test1": (x > lim.ucl) | (x < lim.lcl),  # one point beyond 3 sigma
            "test2": _run(x > lim.center, 9) | _run(x < lim.center, 9),  # 9 in a row on one side
            "test3": _run(step > 0, 5) | _run(step < 0, 5),  # 6 in a row rising or falling (5 steps)
            "mr_out": np.nan_to_num(mr, nan=0.0) > lim.mr_ucl,
        }
    )


def capability(x: np.ndarray, sigma_within: float, target: float = config.TARGET_WEIGHT,
               delta: float = config.DELTA) -> dict[str, float]:  # fmt: skip
    """Cpk on the within (MR) sigma, Ppk on the overall sample SD."""
    x = np.asarray(x, dtype=float)
    lsl, usl = target - delta, target + delta
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    edge = min(usl - mean, mean - lsl)
    return {
        "n": float(len(x)),
        "mean": mean,
        "sigma_within": sigma_within,
        "sigma_overall": sd,
        "cpk": edge / (3 * sigma_within) if sigma_within > 0 else float("nan"),
        "ppk": edge / (3 * sd) if sd > 0 else float("nan"),
        "share_out": float(((x < lsl) | (x > usl)).mean()),
    }


@dataclass
class Adjustment:
    mean: float
    d: float  # mean - target
    noise_sd: float  # SD of the mean of n batches from pure error alone
    adjust: bool
    ph_new: float
    clipped: bool  # the suggested Ph hit the design range


def startup_adjustment(
    batch_means: list[float] | np.ndarray,
    ph_current: float,
    target: float = config.TARGET_WEIGHT,
    threshold: float = ADJ_THRESHOLD,
    slope: float = PH_SLOPE,
) -> Adjustment:
    """Holding-pressure correction from the first batches at the start point (control.md section 2)."""
    x = np.asarray(batch_means, dtype=float)
    if len(x) == 0:
        raise ValueError("at least one batch mean is needed")
    mean = float(x.mean())
    d = mean - target
    adjust = abs(d) > threshold
    raw = ph_current - d / slope if adjust else ph_current
    ph_new = float(np.clip(raw, *PH_RANGE))
    return Adjustment(mean, d, PROVISIONAL_SIGMA / np.sqrt(len(x)), adjust, ph_new, ph_new != raw)
