"""EquiLearn FlockModel: sklearn SGDClassifier for federated student risk prediction.

FedAvg is implemented by averaging coef_ and intercept_ across clients.
SGDClassifier with log_loss is equivalent to logistic regression trained with SGD,
making its parameters directly averageable.
"""

from __future__ import annotations

import io
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "attendance_rate",
    "avg_quiz_score",
    "assignment_completion_rate",
    "login_frequency_per_week",
    "forum_posts_per_week",
]
LABEL = "at_risk"

try:
    from flock_sdk import FlockModel
except ImportError:
    # Fallback for environments without flock_sdk installed
    from abc import ABC, abstractmethod

    class FlockModel(ABC):  # type: ignore[no-redef]
        @abstractmethod
        def init_dataset(self, dataset_path: str) -> None: ...
        @abstractmethod
        def train(self, parameters: bytes) -> bytes: ...
        @abstractmethod
        def evaluate(self, parameters: bytes) -> bytes: ...
        @abstractmethod
        def aggregate(self, parameters_list) -> bytes: ...


def _serialize(coef: np.ndarray, intercept: np.ndarray, scaler: StandardScaler) -> bytes:
    payload = {
        "coef": coef.tolist(),
        "intercept": intercept.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    return json.dumps(payload).encode()


def _deserialize(data: bytes) -> dict:
    return json.loads(data.decode())


class StudentRiskModel(FlockModel):
    """Federated logistic regression for student at-risk prediction."""

    def __init__(self, max_iter: int = 200, random_state: int = 42):
        self.max_iter = max_iter
        self.random_state = random_state
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.student_ids_test = []

    def init_dataset(self, dataset_path: str) -> None:
        df = pd.read_csv(dataset_path)
        df = df.dropna(subset=FEATURES + [LABEL])

        split = int(len(df) * 0.8)
        train_df = df.iloc[:split]
        test_df = df.iloc[split:]

        X_tr = train_df[FEATURES].values
        self.y_train = train_df[LABEL].values.astype(int)
        self.scaler.fit(X_tr)
        self.X_train = self.scaler.transform(X_tr)

        X_te = test_df[FEATURES].values
        self.y_test = test_df[LABEL].values.astype(int)
        self.X_test = self.scaler.transform(X_te)

        self.student_ids_test = (
            test_df["student_id"].tolist()
            if "student_id" in test_df.columns
            else [f"S{i}" for i in range(len(test_df))]
        )
        self.school_name = df["school"].iloc[0] if "school" in df.columns else "Unknown"

    def _build_model(self, params: dict | None = None) -> SGDClassifier:
        clf = SGDClassifier(
            loss="log_loss",
            max_iter=self.max_iter,
            random_state=self.random_state,
            warm_start=False,
        )
        # Partial-fit requires at least one call to set classes
        clf.partial_fit(self.X_train[:1], self.y_train[:1], classes=[0, 1])
        if params is not None:
            clf.coef_ = np.array(params["coef"])
            clf.intercept_ = np.array(params["intercept"])
        return clf

    def train(self, parameters) -> bytes:
        params = _deserialize(parameters) if parameters else None
        clf = self._build_model(params)
        clf.fit(self.X_train, self.y_train)
        return _serialize(clf.coef_, clf.intercept_, self.scaler)

    def evaluate(self, parameters: bytes) -> float:
        params = _deserialize(parameters)
        clf = self._build_model(params)
        # Override scaler with the one from parameters so evaluation is consistent
        self.scaler.mean_ = np.array(params["scaler_mean"])
        self.scaler.scale_ = np.array(params["scaler_scale"])
        X_te = self.scaler.transform(
            pd.read_csv(self._dataset_path)[FEATURES].values
            if hasattr(self, "_dataset_path") else self.X_test
        )
        y_pred = clf.predict(self.X_test)
        return float(accuracy_score(self.y_test, y_pred))

    def aggregate(self, parameters_list) -> bytes:
        decoded = [_deserialize(p) for p in parameters_list]
        avg_coef = np.mean([np.array(d["coef"]) for d in decoded], axis=0)
        avg_intercept = np.mean([np.array(d["intercept"]) for d in decoded], axis=0)
        # Use first client's scaler stats (all are pre-standardized similarly)
        scaler = StandardScaler()
        scaler.mean_ = np.mean([np.array(d["scaler_mean"]) for d in decoded], axis=0)
        scaler.scale_ = np.mean([np.array(d["scaler_scale"]) for d in decoded], axis=0)
        return _serialize(avg_coef, avg_intercept, scaler)

    def get_metrics(self, parameters: bytes) -> dict:
        params = _deserialize(parameters)
        clf = self._build_model(params)
        y_pred = clf.predict(self.X_test)
        proba = clf.predict_proba(self.X_test)[:, 1]
        return {
            "accuracy": round(float(accuracy_score(self.y_test, y_pred)), 4),
            "precision": round(float(precision_score(self.y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(self.y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(self.y_test, y_pred, zero_division=0)), 4),
            "risk_rate": round(float(y_pred.mean()), 4),
        }

    def predict_proba_test(self, parameters: bytes) -> list[tuple[str, float, int]]:
        """Returns list of (student_id, risk_score, true_label)."""
        params = _deserialize(parameters)
        clf = self._build_model(params)
        proba = clf.predict_proba(self.X_test)[:, 1]
        return list(zip(self.student_ids_test, proba.round(4).tolist(), self.y_test.tolist()))
