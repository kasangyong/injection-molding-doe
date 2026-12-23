"""Loader with the validation lock.

``load()`` returns batches 1-768 by default. Batches 769-1000 are returned only when
``reports/validation_unlock`` exists, which run_validate.py creates after checking that the
criteria file is committed. This keeps the validation set closed during the analysis.
"""

from __future__ import annotations

import hashlib
from typing import Literal

import numpy as np
import pandas as pd

from doe import config

Period = Literal["analysis", "validation", "all"]


class ValidationLockedError(RuntimeError):
    """Raised when validation batches are requested before the unlock file exists."""


def md5(path: str | None = None) -> str:
    target = config.DATASET if path is None else path
    with open(target, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def _read_raw() -> pd.DataFrame:
    return pd.read_csv(config.DATASET)


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Recording-error cleaning, then per-batch weight mean, SD (ddof=1), part count and ln(SD).

    Rules fixed in docs/phases/measure.md:
    - a part more than PART_GROSS_DEV from its batch median is set to missing (``n_gross_parts``)
    - ``energy_clean`` drops energy above ENERGY_RATIO x the median of G batches
    """
    out = frame.copy()
    raw = out[config.WEIGHT_COLS].astype(float)
    gross = raw.sub(raw.median(axis=1), axis=0).abs() > config.PART_GROSS_DEV
    out["n_gross_parts"] = gross.sum(axis=1)
    weights = raw.mask(gross)
    out[config.WEIGHT_COLS] = weights
    out["n_parts"] = weights.notna().sum(axis=1)
    out["w_mean"] = weights.mean(axis=1)
    out["w_sd"] = weights.std(axis=1, ddof=1)
    sd = out["w_sd"].where(out["n_parts"] >= 3)
    out["ln_s"] = np.log(sd.where(sd > 0))
    out["is_G"] = (out["label_viability"] == "G").astype(int)
    out["label_ord"] = out["label_viability"].map({"R": 0, "Y": 1, "G": 2})
    if "energy" in out.columns:
        e_g = out.loc[out["is_G"] == 1, "energy"].dropna()
        limit = config.ENERGY_RATIO * e_g.median()
        out["energy_clean"] = out["energy"].where(out["energy"] <= limit)
    return out


def load(period: Period = "analysis") -> pd.DataFrame:
    if period in ("validation", "all") and not config.VALIDATION_UNLOCK.exists():
        raise ValidationLockedError(
            f"validation batches are locked until {config.VALIDATION_UNLOCK} exists (plan 4.4)"
        )
    raw = _read_raw()
    if period == "analysis":
        keep = raw["batch"].isin(config.ANALYSIS_BATCHES)
    elif period == "validation":
        keep = raw["batch"].isin(config.VALIDATION_BATCHES)
    else:
        keep = pd.Series(True, index=raw.index)
    return add_derived(raw[keep].reset_index(drop=True))


def row_count() -> int:
    """Total rows in the file, without exposing any validation values."""
    return int(len(_read_raw()))
