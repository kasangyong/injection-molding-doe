import numpy as np
import pytest

from doe import models


def test_conformal_quantile_finite_sample() -> None:
    resid = np.arange(1, 20, dtype=float)  # n = 19
    # ceil(20 * 0.9) = 18 -> 18th smallest
    assert models.conformal_quantile(resid, 0.10) == 18.0
    assert models.conformal_quantile(resid[:5], 0.10) == float("inf")


def test_choose_regressor_rule() -> None:
    assert models.choose_regressor(1.0, 0.94) == "GP"
    assert models.choose_regressor(1.0, 0.96) == "RSM"
    assert models.choose_regressor(1.0, 1.2) == "RSM"


def test_rsm_recovers_quadratic() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 6))
    y = 1 + 2 * X[:, 0] - 3 * X[:, 0] ** 2 + 0.5 * X[:, 1] * X[:, 2]
    fit = models.RSM().fit(X, y)
    assert fit.result is not None
    assert fit.result.params["Tinj"] == pytest.approx(2)
    assert fit.result.params["Tinj^2"] == pytest.approx(-3)
    assert fit.result.params["tinj:Pinj"] == pytest.approx(0.5)
