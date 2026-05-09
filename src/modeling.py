from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN, build_features


def _make_regressor(random_state: int = 42):
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            n_estimators=450,
            learning_rate=0.035,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
        )
    except Exception:
        return HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.045,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=random_state,
        )


def make_pipeline(random_state: int = 42) -> Pipeline:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", _make_regressor(random_state=random_state)),
        ]
    )


def mean_absolute_percentage_error_safe(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


@dataclass
class EvaluationResult:
    mae: float
    mape: float
    rows: int
    start_date: str
    end_date: str


def train_test_split_time(df: pd.DataFrame, test_weeks: int = 16):
    cutoff = df["date"].max() - pd.Timedelta(weeks=test_weeks)
    train_df = df[df["date"] <= cutoff].copy()
    test_df = df[df["date"] > cutoff].copy()
    return train_df, test_df


def evaluate_model(model: Pipeline, test_df: pd.DataFrame) -> EvaluationResult:
    preds = model.predict(test_df[FEATURE_COLUMNS])
    preds = np.clip(preds, 0, None)
    return EvaluationResult(
        mae=float(mean_absolute_error(test_df[TARGET_COLUMN], preds)),
        mape=mean_absolute_percentage_error_safe(test_df[TARGET_COLUMN], preds),
        rows=len(test_df),
        start_date=test_df["date"].min().date().isoformat(),
        end_date=test_df["date"].max().date().isoformat(),
    )


def rolling_backtest(feature_df: pd.DataFrame, initial_train_weeks: int = 180, horizon_weeks: int = 4, step_weeks: int = 8) -> pd.DataFrame:
    dates = sorted(feature_df["date"].unique())
    rows = []
    start_idx = initial_train_weeks
    while start_idx + horizon_weeks <= len(dates):
        train_end = dates[start_idx - 1]
        test_start = dates[start_idx]
        test_end = dates[start_idx + horizon_weeks - 1]
        train_df = feature_df[feature_df["date"] <= train_end]
        test_df = feature_df[(feature_df["date"] >= test_start) & (feature_df["date"] <= test_end)]
        if train_df.empty or test_df.empty:
            start_idx += step_weeks
            continue
        model = make_pipeline()
        model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
        metrics = evaluate_model(model, test_df)
        rows.append(
            {
                "train_end": pd.Timestamp(train_end).date().isoformat(),
                "test_start": metrics.start_date,
                "test_end": metrics.end_date,
                "horizon_weeks": horizon_weeks,
                "rows": metrics.rows,
                "mae": metrics.mae,
                "mape": metrics.mape,
            }
        )
        start_idx += step_weeks
    return pd.DataFrame(rows)


def train_final_model(raw_df: pd.DataFrame, model_path: str | Path = "models/forecast_model.joblib") -> tuple[Pipeline, pd.DataFrame]:
    feature_df = build_features(raw_df, drop_missing_lags=True)
    model = make_pipeline()
    model.fit(feature_df[FEATURE_COLUMNS], feature_df[TARGET_COLUMN])
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model, feature_df


def load_model(model_path: str | Path = "models/forecast_model.joblib") -> Pipeline | None:
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)
