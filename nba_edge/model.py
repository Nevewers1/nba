"""Two-stage count model with fitted dispersion and a market-anchored blend.

1. Gradient-boosted minutes projection.
2. Per-market Poisson-loss gradient boosting for the expected count, given the
   minutes projection and pregame context.
3. Negative-binomial spread (variance = mu + alpha*mu^2), alpha fitted per
   market on out-of-fold predictions, turns the mean into P(over line).
4. `Blend`: logistic regression of outcomes on the model's and the
   bookmaker's no-vig log-odds. The market is the prior; the model only
   moves the final probability as far as past results justify.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict

from .features import FEATURES, TARGETS

MODEL_VERSION = "v5.0-market-anchored"
SEED = 20261205


def _gbm(loss: str) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss=loss, learning_rate=0.06, max_iter=160, max_leaf_nodes=15,
                                         min_samples_leaf=60, l2_regularization=1.0, random_state=SEED)


def fit_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    """Maximum-likelihood NB2 dispersion for counts y with means mu."""
    mu = np.clip(mu, 1e-3, None)

    def nll(log_a: float) -> float:
        n = 1.0 / np.exp(log_a)
        return -stats.nbinom.logpmf(y, n, n / (n + mu)).sum()

    res = optimize.minimize_scalar(nll, bounds=(-9.0, 1.0), method="bounded")
    return float(np.exp(res.x))


def prob_over(mu, alpha: float, line) -> np.ndarray:
    """P(count > line) for a half-point or whole line (whole-line pushes excluded by caller)."""
    mu = np.clip(np.asarray(mu, float), 1e-3, None)
    k = np.floor(np.asarray(line, float))
    if alpha < 1e-4:
        return stats.poisson.sf(k, mu)
    n = 1.0 / alpha
    return stats.nbinom.sf(k, n, n / (n + mu))


class PropModel:
    def __init__(self, markets: tuple[str, ...] = tuple(TARGETS), features: list[str] | None = None):
        self.markets = markets
        self.features = list(features or FEATURES)
        self.minutes = None
        self.stat: dict[str, HistGradientBoostingRegressor] = {}
        self.alpha: dict[str, float] = {}
        self.n_train = 0

    @staticmethod
    def trainable(f: pd.DataFrame) -> pd.DataFrame:
        return f[(~f["is_future"]) & (f["n_prior"] >= 3) & f["MIN"].notna()]

    def fit(self, f: pd.DataFrame) -> "PropModel":
        tr = self.trainable(f)
        self.n_train = len(tr)
        X = tr[self.features].to_numpy(float)
        cv = KFold(3)
        self.minutes = _gbm("squared_error").fit(X, tr["MIN"])
        oof_min = cross_val_predict(_gbm("squared_error"), X, tr["MIN"], cv=cv)
        X2 = np.column_stack([X, oof_min])
        for m in self.markets:
            y = tr[f"y_{m}"].to_numpy(float)
            oof_mu = cross_val_predict(_gbm("poisson"), X2, y, cv=cv)
            self.alpha[m] = fit_alpha(y, oof_mu)
            self.stat[m] = _gbm("poisson").fit(X2, y)
        return self

    def predict(self, f: pd.DataFrame) -> pd.DataFrame:
        X = f[self.features].to_numpy(float)
        pm = self.minutes.predict(X)
        out = pd.DataFrame({"pred_min": pm}, index=f.index)
        X2 = np.column_stack([X, pm])
        for m in self.markets:
            out[f"mu_{m}"] = self.stat[m].predict(X2)
        return out


def prob_push(mu, alpha: float, line) -> np.ndarray:
    """P(count == line): zero for half-point lines, the exact-hit mass for whole lines."""
    mu = np.clip(np.asarray(mu, float), 1e-3, None)
    line = np.asarray(line, float)
    k = np.floor(line)
    pmf = stats.poisson.pmf(k, mu) if alpha < 1e-4 else stats.nbinom.pmf(k, 1.0 / alpha, (1.0 / alpha) / (1.0 / alpha + mu))
    return np.where(line == k, pmf, 0.0)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Blend:
    """P(over) from model and market log-odds, fitted on past settled props."""

    def __init__(self):
        self.lr: LogisticRegression | None = None
        self.n = 0

    def fit(self, p_model, p_market, over_won) -> "Blend":
        X = np.column_stack([_logit(p_model), _logit(p_market)])
        self.lr = LogisticRegression(C=10.0).fit(X, np.asarray(over_won, int))
        self.n = len(X)
        return self

    def predict(self, p_model, p_market) -> np.ndarray:
        return self.lr.predict_proba(np.column_stack([_logit(p_model), _logit(p_market)]))[:, 1]

    @property
    def weights(self) -> dict:
        return {"model": float(self.lr.coef_[0][0]), "market": float(self.lr.coef_[0][1]),
                "intercept": float(self.lr.intercept_[0]), "n": self.n}
