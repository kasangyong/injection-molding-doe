"""ANOVA/regression code checked against the NIST e-Handbook eddy current 2^3 case study.

Reference values: https://www.itl.nist.gov/div898/handbook/pri/section6/pri615.htm (coefficients)
and pri616.htm (residual SD of the model Mean + X1 + X2).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from doe import design, models

DATA = Path(__file__).parent / "data" / "SPLETT3.DAT"
NIST_COEF = {
    "const": 2.65875,
    "X1": 1.55125,
    "X2": -0.43375,
    "X3": 0.10625,
    "X1:X2": 0.06375,
    "X1:X3": 0.12375,
    "X2:X3": 0.14875,
    "X1:X2:X3": 0.07125,
}


def _load() -> pd.DataFrame:
    lines = DATA.read_text().splitlines()
    rows = []
    for ln in lines:
        parts = ln.split()
        try:
            rows.append([float(v) for v in parts]) if len(parts) == 5 else None
        except ValueError:
            continue
    frame = pd.DataFrame([r[:4] for r in rows], columns=["Y", "X1", "X2", "X3"]).astype(float)
    assert len(frame) == 8
    return frame


def test_full_model_coefficients_match_nist() -> None:
    frame = _load()
    terms = design.full_factorial_terms(["X1", "X2", "X3"])
    fit = models.fit_ols(frame[["X1", "X2", "X3"]], frame["Y"], terms)
    for name, value in NIST_COEF.items():
        assert fit.params[name] == pytest.approx(value, abs=1e-9)


def test_effects_are_twice_the_coefficients() -> None:
    frame = _load()
    hi = frame.loc[frame["X1"] > 0, "Y"].mean()
    lo = frame.loc[frame["X1"] < 0, "Y"].mean()
    assert hi - lo == pytest.approx(2 * NIST_COEF["X1"])


def test_reduced_model_residual_sd_matches_nist() -> None:
    frame = _load()
    fit = models.fit_ols(frame[["X1", "X2", "X3"]], frame["Y"], ["X1", "X2"])
    assert np.sqrt(fit.scale) == pytest.approx(0.30429, abs=5e-6)
