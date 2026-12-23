"""Fit the main models on the analysis batches (shared by Analyze, Improve and Validate)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd

from doe import design, models

RESPONSES = {"w_mean": "무게 평균 (g)", "ln_s": "ln(배치 안 SD)", "energy_clean": "에너지 (Wh)"}
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def g_frame(df: pd.DataFrame, response: str) -> pd.DataFrame:
    """G batches with the response present."""
    return df[(df["is_G"] == 1) & df[response].notna()].reset_index(drop=True)


def X_of(frame: pd.DataFrame) -> np.ndarray:
    return design.code(frame).to_numpy()


@dataclass
class Fitted:
    terms: dict[str, list[str]] = field(default_factory=dict)
    rsm: dict[str, models.RSM] = field(default_factory=dict)
    logit: models.PenalizedLogit | None = None
    logit_C: float = 1.0
    s_max: float = 0.0
    gp_w: models.GPR | None = None  # supplementary weight model (plan 3.1)


def choose_C(X: np.ndarray, y: np.ndarray) -> tuple[float, pd.DataFrame]:
    """L2 strength by 5-fold CV log loss (plan 4.2)."""
    rows = []
    for C in C_GRID:
        res = models.cv_classifier(partial(models.PenalizedLogit, C=C), X, y, folds=5)
        rows.append({"C": C, "log_loss": res.log_loss, "auc": res.auc})
    table = pd.DataFrame(rows)
    best = int(np.argmin(table["log_loss"].to_numpy()))
    return float(table["C"].iloc[best]), table


def fit_all(df: pd.DataFrame) -> Fitted:
    out = Fitted()
    for resp in RESPONSES:
        frame = g_frame(df, resp)
        coded = design.code(frame)
        terms = models.backward_eliminate(coded, frame[resp], design.rsm_terms())
        out.terms[resp] = terms
        out.rsm[resp] = models.RSM(terms).fit(coded.to_numpy(), frame[resp].to_numpy())
    X, y = X_of(df), df["is_G"].to_numpy()
    out.logit_C, _ = choose_C(X, y)
    out.logit = models.PenalizedLogit(C=out.logit_C).fit(X, y)
    out.s_max = float(g_frame(df, "w_sd")["w_sd"].median())
    return out


def fit_gp_weight(df: pd.DataFrame, fitted: Fitted) -> Fitted:
    """Add the supplementary GP weight model (CV showed >5% lower RMSE than the RSM, analyze.md)."""
    frame = g_frame(df, "w_mean")
    fitted.gp_w = models.GPR().fit(X_of(frame), frame["w_mean"].to_numpy())
    return fitted
