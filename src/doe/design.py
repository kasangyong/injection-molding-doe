"""Factor coding, model terms and checks of the structured design."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from doe import config


def code(frame: pd.DataFrame, factors: list[str] | None = None) -> pd.DataFrame:
    """Map each factor to [-1, 1] over its design range."""
    factors = factors or config.FACTORS
    out = pd.DataFrame(index=frame.index)
    for f in factors:
        lo, hi = config.RANGES[f]
        out[f] = (frame[f].astype(float) - (lo + hi) / 2) / ((hi - lo) / 2)
    return out


def decode(coded: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=coded.index)
    for f in coded.columns:
        lo, hi = config.RANGES[f]
        out[f] = coded[f] * (hi - lo) / 2 + (lo + hi) / 2
    return out


def rsm_terms(factors: list[str] | None = None, quadratic: list[str] | None = None) -> list[str]:
    """Linear + squared (3+ level factors) + all two-factor interactions."""
    factors = factors or config.FACTORS
    quadratic = config.QUADRATIC if quadratic is None else quadratic
    terms = list(factors)
    terms += [f"{f}^2" for f in quadratic]
    terms += [f"{a}:{b}" for a, b in combinations(factors, 2)]
    return terms


def full_factorial_terms(factors: list[str]) -> list[str]:
    """All main effects and interactions of a two-level design, e.g. X1, X2, X1:X2."""
    terms: list[str] = []
    for k in range(1, len(factors) + 1):
        terms += [":".join(c) for c in combinations(factors, k)]
    return terms


def features(coded: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """Model matrix (without intercept) for the named terms on coded factors."""
    cols: dict[str, np.ndarray] = {}
    for t in terms:
        if t.endswith("^2"):
            cols[t] = coded[t[:-2]].to_numpy() ** 2
        else:
            parts = t.split(":")
            val = np.ones(len(coded))
            for p in parts:
                val = val * coded[p].to_numpy()
            cols[t] = val
    return pd.DataFrame(cols, index=coded.index)


def check_levels(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed levels per factor against the expected design levels."""
    rows = []
    for f in config.FACTORS:
        seen = sorted(frame[f].dropna().unique().tolist())
        rows.append(
            {
                "factor": f,
                "expected": config.LEVELS[f],
                "observed": seen,
                "match": np.allclose(sorted(seen), config.LEVELS[f]) if len(seen) == len(config.LEVELS[f]) else False,
            }
        )
    return pd.DataFrame(rows)


def n_unique_settings(frame: pd.DataFrame) -> int:
    return int(frame[config.FACTORS].drop_duplicates().shape[0])


def is_full_factorial(frame: pd.DataFrame) -> bool:
    """True when every combination of the expected levels appears exactly once."""
    expected = int(np.prod([len(v) for v in config.LEVELS.values()]))
    levels_ok = bool(check_levels(frame)["match"].all())
    counts = frame.groupby(config.FACTORS).size()
    return levels_ok and len(frame) == expected and len(counts) == expected and bool((counts == 1).all())
