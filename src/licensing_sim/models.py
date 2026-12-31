"""Logistic regression models: oracle vs historical, with and without proxy.

Feature sets are explicitly defined so a test can assert no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ORACLE_FEATURES = [
    "technical_competence",
    "financial_capacity",
    "documentation_observed",
    "prior_compliance",
    "operational_readiness",
    "application_complexity",
]

HISTORICAL_FEATURES_NO_PROXY = list(ORACLE_FEATURES)
HISTORICAL_FEATURES_WITH_PROXY = ORACLE_FEATURES + ["proxy"]

# These must NEVER appear in any feature list.
FORBIDDEN_FEATURES = [
    "is_group_b",
    "group",
    "y_true",
    "y_hist",
    "p_true",
    "p_hist",
    "split",
]


def _fit(df_train: pd.DataFrame, features: list[str], target: str) -> LogisticRegression:
    X = df_train[features].to_numpy()
    y = df_train[target].to_numpy()
    model = LogisticRegression(max_iter=2000, solver="lbfgs")
    model.fit(X, y)
    return model


def fit_oracle(df_train: pd.DataFrame) -> LogisticRegression:
    """Trained on LATENT y_true, using observed legitimate features."""
    return _fit(df_train, ORACLE_FEATURES, "y_true")


def fit_historical_with_proxy(df_train: pd.DataFrame) -> LogisticRegression:
    """Trained on BIASED y_hist, with proxy in the feature set."""
    return _fit(df_train, HISTORICAL_FEATURES_WITH_PROXY, "y_hist")


def fit_historical_without_proxy(df_train: pd.DataFrame) -> LogisticRegression:
    """Ablation: trained on BIASED y_hist, proxy removed."""
    return _fit(df_train, HISTORICAL_FEATURES_NO_PROXY, "y_hist")


def predict_proba(model: LogisticRegression, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Return P(target = 1) for each row."""
    return model.predict_proba(df[features].to_numpy())[:, 1]

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt_scaler(proba: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling on validation probabilities and validation labels."""
    X = _logit(proba).reshape(-1, 1)
    scaler = LogisticRegression(max_iter=2000, solver="lbfgs", C=1e6)
    scaler.fit(X, np.asarray(y).astype(int))
    return scaler


def apply_platt_scaler(scaler: LogisticRegression, proba: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt scaler to test probabilities."""
    X = _logit(proba).reshape(-1, 1)
    return scaler.predict_proba(X)[:, 1]