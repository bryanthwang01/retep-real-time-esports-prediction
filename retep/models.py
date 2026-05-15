from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    roc_auc: float | None
    log_loss: float
    brier: float


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> Metrics:
    y_hat = (proba >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, y_hat))
    try:
        auc = float(roc_auc_score(y_true, proba))
    except ValueError:
        auc = None
    ll = float(log_loss(y_true, proba, labels=[0, 1]))
    br = float(brier_score_loss(y_true, proba))
    return Metrics(accuracy=acc, roc_auc=auc, log_loss=ll, brier=br)


def logistic_model(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def rf_model(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )


def reliability_bins(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10):
    prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="uniform")
    return prob_true, prob_pred
