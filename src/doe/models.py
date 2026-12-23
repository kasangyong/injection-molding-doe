"""Regression, ANOVA, classification and interval tools used across the phases."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

from doe import config, design


class Regressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Regressor: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Classifier: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


# ---------------------------------------------------------------- OLS / RSM


def fit_ols(coded: pd.DataFrame, y: pd.Series, terms: list[str]) -> sm.regression.linear_model.RegressionResultsWrapper:
    X = sm.add_constant(design.features(coded, terms), has_constant="add")
    return sm.OLS(y.to_numpy(dtype=float), X).fit()


class RSM:
    """Second-order polynomial on coded factors (plan 4.2), sklearn-style for CV."""

    def __init__(self, terms: list[str] | None = None) -> None:
        self.terms = terms or design.rsm_terms()
        self.result: sm.regression.linear_model.RegressionResultsWrapper | None = None

    def _X(self, X: np.ndarray) -> pd.DataFrame:
        coded = pd.DataFrame(X, columns=config.FACTORS)
        return sm.add_constant(design.features(coded, self.terms), has_constant="add")

    def fit(self, X: np.ndarray, y: np.ndarray) -> RSM:
        self.result = sm.OLS(np.asarray(y, dtype=float), self._X(X)).fit()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.result is not None
        return np.asarray(self.result.predict(self._X(X)))

    def predict_dist(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and SD of a new observation (parameter + residual uncertainty)."""
        assert self.result is not None
        pred = self.result.get_prediction(self._X(X))
        se_mean = np.asarray(pred.se_mean)
        sd = np.sqrt(se_mean**2 + self.result.scale)
        return np.asarray(pred.predicted_mean), sd


def standardized_effects(result: sm.regression.linear_model.RegressionResultsWrapper) -> pd.DataFrame:
    """Coefficient, t value and Holm-adjusted p for every term except the intercept."""
    table = pd.DataFrame(
        {"coef": result.params, "se": result.bse, "t": result.tvalues, "p": result.pvalues}
    ).drop(index="const")
    table["p_holm"] = multipletests(table["p"], method="holm")[1]
    table["abs_t"] = table["t"].abs()
    return table.sort_values("abs_t", ascending=False)


def anova_categorical(frame: pd.DataFrame, response: str, factors: list[str] | None = None) -> pd.DataFrame:
    """Type II ANOVA, categorical main effects + all two-factor interactions.

    Higher-order interactions are pooled into the error term (plan 4.2). Adds partial eta squared
    and Holm-adjusted p values.
    """
    factors = factors or config.FACTORS
    main = " + ".join(f"C({f})" for f in factors)
    formula = f"{response} ~ ({main}) ** 2"
    fit = smf.ols(formula, data=frame).fit()
    table = anova_lm(fit, typ=2)
    resid_ss = float(table.loc["Residual", "sum_sq"])
    table["partial_eta2"] = table["sum_sq"] / (table["sum_sq"] + resid_ss)
    terms = table.index != "Residual"
    table.loc[terms, "p_holm"] = multipletests(table.loc[terms, "PR(>F)"].fillna(1.0), method="holm")[1]
    table.index = [
        i.replace("C(", "").replace(")", "") if i != "Residual" else i for i in table.index.astype(str)
    ]
    return table


# ---------------------------------------------------------------- GP


class GPR:
    """Gaussian process regressor on coded factors with standardized response."""

    def __init__(self, seed: int = config.SEED) -> None:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(len(config.FACTORS)), length_scale_bounds=(1e-2, 1e2), nu=2.5
        ) + WhiteKernel(1e-2, (1e-6, 1e1))
        self.model = GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> GPR:
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(X))

    def predict_dist(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, sd = self.model.predict(X, return_std=True)  # includes the white-noise term
        return np.asarray(mean), np.asarray(sd)


# ---------------------------------------------------------------- CV


@dataclass
class CVResult:
    rmse: float
    oof: np.ndarray


def cv_regression(factory: Callable[[], Regressor], X: np.ndarray, y: np.ndarray, folds: int = config.CV_FOLDS,
                  seed: int = config.SEED) -> CVResult:
    oof = np.empty(len(y))
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        model = factory().fit(X[train], y[train])
        oof[test] = model.predict(X[test])
    return CVResult(rmse=float(np.sqrt(np.mean((oof - y) ** 2))), oof=oof)


def choose_regressor(rmse_rsm: float, rmse_gp: float) -> str:
    """Plan 4.2: lower CV RMSE wins; under a 5% difference the RSM is kept."""
    if rmse_gp < rmse_rsm * 0.95:
        return "GP"
    return "RSM"


# ---------------------------------------------------------------- classification


class PenalizedLogit:
    """L2 logistic regression on the RSM features (handles quasi-complete separation)."""

    def __init__(self, C: float = 1.0, terms: list[str] | None = None) -> None:
        self.terms = terms or design.rsm_terms()
        self.model = LogisticRegression(C=C, max_iter=5000)

    def _X(self, X: np.ndarray) -> np.ndarray:
        return design.features(pd.DataFrame(X, columns=config.FACTORS), self.terms).to_numpy()

    def fit(self, X: np.ndarray, y: np.ndarray) -> PenalizedLogit:
        self.model.fit(self._X(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._X(X)))


class GPC:
    def __init__(self, seed: int = config.SEED) -> None:
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.ones(len(config.FACTORS)), (1e-2, 1e2))
        self.model = GaussianProcessClassifier(kernel=kernel, random_state=seed, n_restarts_optimizer=1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GPC:
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))


@dataclass
class CVClass:
    log_loss: float
    auc: float
    oof: np.ndarray


def cv_classifier(factory: Callable[[], Classifier], X: np.ndarray, y: np.ndarray, folds: int = 5,
                  seed: int = config.SEED) -> CVClass:
    oof = np.empty(len(y))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        oof[test] = factory().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    clipped = np.clip(oof, 1e-6, 1 - 1e-6)
    return CVClass(log_loss=float(log_loss(y, clipped)), auc=float(roc_auc_score(y, oof)), oof=oof)


# ---------------------------------------------------------------- conformal


def conformal_quantile(abs_resid: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1)(1-alpha))-th smallest absolute residual."""
    n = len(abs_resid)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(abs_resid)[k - 1])



# ---------------------------------------------------------------- model reduction


def _removable(terms: list[str]) -> list[str]:
    """Terms whose removal keeps the model hierarchical."""
    out = []
    for t in terms:
        if t.endswith("^2") or ":" in t:
            out.append(t)
            continue
        parents = [u for u in terms if u != t and (u == f"{t}^2" or t in u.split(":"))]
        if not parents:
            out.append(t)
    return out


def backward_eliminate(coded: pd.DataFrame, y: pd.Series, terms: list[str], alpha: float = 0.05) -> list[str]:
    """Hierarchical backward elimination (Minitab style): drop the largest p > alpha among removable terms."""
    current = list(terms)
    while True:
        fit = fit_ols(coded, y, current)
        cand = _removable(current)
        pvals = fit.pvalues[cand]
        worst = pvals.idxmax()
        if pvals[worst] <= alpha:
            return current
        current.remove(worst)


def model_summary(fit: sm.regression.linear_model.RegressionResultsWrapper) -> dict[str, float]:
    """S, R-sq, R-sq(adj) and R-sq(pred) as Minitab reports them."""
    infl = fit.get_influence()
    press = float(np.sum((fit.resid / (1 - infl.hat_matrix_diag)) ** 2))
    sst = float(np.sum((fit.model.endog - fit.model.endog.mean()) ** 2))
    return {
        "n": int(fit.nobs),
        "terms": int(fit.df_model),
        "S": float(np.sqrt(fit.scale)),
        "R2": float(fit.rsquared),
        "R2_adj": float(fit.rsquared_adj),
        "R2_pred": 1 - press / sst,
    }
