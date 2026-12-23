"""Predictions, desirability, operating windows and probability of conformance (plan 4.3)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm

from doe import config, design
from doe.fit import Fitted


@dataclass
class Bounds:
    """Desirability anchors fixed from the analysis batches."""

    s_low: float  # smallest fitted within-batch SD among G analysis batches
    s_max: float
    e_low: float  # 5th percentile of G energy
    e_high: float  # 95th percentile of G energy


def grid(steps: int = config.GRID_STEPS) -> pd.DataFrame:
    """Coded grid: 13 points for Tinj, tinj, Pinj, Ph; 3 points for the two-level factors Bp, th."""
    axes = [np.linspace(-1, 1, steps if f in config.QUADRATIC else 3) for f in config.FACTORS]
    return pd.DataFrame(list(product(*axes)), columns=config.FACTORS)


def predict(fitted: Fitted, coded: pd.DataFrame) -> pd.DataFrame:
    X = coded[config.FACTORS].to_numpy()
    assert fitted.logit is not None
    out = pd.DataFrame(index=coded.index)
    out["p_G"] = fitted.logit.predict_proba(X)[:, 1]
    out["w_mu"], out["w_psd"] = fitted.rsm["w_mean"].predict_dist(X)  # predictive SD, not the part SD
    out["ls_mu"], out["ls_sd"] = fitted.rsm["ln_s"].predict_dist(X)
    out["s_pred"] = np.exp(out["ls_mu"])
    out["e_mu"] = fitted.rsm["energy_clean"].predict(X)
    if fitted.gp_w is not None:
        mu, sd = [], []
        for start in range(0, len(X), 20000):  # chunked: the GP kernel matrix is n_pred x n_train
            m, s = fitted.gp_w.predict_dist(X[start : start + 20000])
            mu.append(m)
            sd.append(s)
        out["w_mu_gp"], out["w_psd_gp"] = np.concatenate(mu), np.concatenate(sd)
    return out


def gp_view(pred: pd.DataFrame) -> pd.DataFrame:
    """Same predictions with the GP weight model in place of the RSM weight model."""
    view = pred.copy()
    view["w_mu"], view["w_psd"] = pred["w_mu_gp"], pred["w_psd_gp"]
    return view


def desirability(pred: pd.DataFrame, b: Bounds) -> pd.DataFrame:
    """Derringer-Suich individual and composite desirability (weights 1, equal importance)."""
    d = pd.DataFrame(index=pred.index)
    d["d_G"] = ((pred["p_G"] - 0.5) / (0.95 - 0.5)).clip(0, 1)
    d["d_w"] = (1 - (pred["w_mu"] - config.TARGET_WEIGHT).abs() / config.DELTA).clip(0, 1)
    d["d_s"] = ((b.s_max - pred["s_pred"]) / (b.s_max - b.s_low)).clip(0, 1)
    d["d_E"] = ((b.e_high - pred["e_mu"]) / (b.e_high - b.e_low)).clip(0, 1)
    d["D"] = (d["d_G"] * d["d_w"] * d["d_s"] * d["d_E"]) ** 0.25
    return d


def in_window(pred: pd.DataFrame, s_max: float) -> pd.Series:
    """Overlaid-contour window: every mean prediction meets its requirement."""
    return (
        (pred["p_G"] >= 0.9)
        & ((pred["w_mu"] - config.TARGET_WEIGHT).abs() <= config.DELTA)
        & (pred["s_pred"] <= s_max)
    )


def p_conform(pred: pd.DataFrame, s_max: float) -> pd.Series:
    """P(G) x P(|W - T| <= delta) x P(ln s <= ln s_max), independence assumed (plan 4.3)."""
    lo, hi = config.TARGET_WEIGHT - config.DELTA, config.TARGET_WEIGHT + config.DELTA
    p_w = norm.cdf((hi - pred["w_mu"]) / pred["w_psd"]) - norm.cdf((lo - pred["w_mu"]) / pred["w_psd"])
    p_s = norm.cdf((np.log(s_max) - pred["ls_mu"]) / pred["ls_sd"])
    return pd.Series(pred["p_G"].to_numpy() * p_w * p_s, index=pred.index)


def perturb(point: pd.Series, frac: float = 0.25) -> pd.DataFrame:
    """All 2^6 corners of +/- frac x level spacing around a coded point, clipped to the design range."""
    rows = []
    for signs in product([-1, 1], repeat=len(config.FACTORS)):
        row = {}
        for f, sgn in zip(config.FACTORS, signs, strict=True):
            lo, hi = config.RANGES[f]
            spacing = (config.LEVELS[f][1] - config.LEVELS[f][0]) / ((hi - lo) / 2)  # in coded units
            row[f] = float(np.clip(point[f] + sgn * frac * spacing, -1, 1))
        rows.append(row)
    return pd.DataFrame(rows)


def natural(coded: pd.DataFrame) -> pd.DataFrame:
    return design.decode(coded[config.FACTORS])
