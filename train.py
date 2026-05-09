from __future__ import annotations

import json
from pathlib import Path

from src.data import load_sales_data, summarize_data
from src.features import build_features
from src.modeling import evaluate_model, rolling_backtest, train_final_model, train_test_split_time, make_pipeline
from src.features import FEATURE_COLUMNS, TARGET_COLUMN


def main() -> None:
    raw_df = load_sales_data()
    summary = summarize_data(raw_df)
    feature_df = build_features(raw_df, drop_missing_lags=True)

    train_df, test_df = train_test_split_time(feature_df, test_weeks=16)
    holdout_model = make_pipeline()
    holdout_model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    holdout_metrics = evaluate_model(holdout_model, test_df)

    backtest = rolling_backtest(feature_df)
    model, _ = train_final_model(raw_df)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    backtest.to_csv(models_dir / "rolling_backtest.csv", index=False)
    metrics = {
        "data_summary": summary,
        "holdout": holdout_metrics.__dict__,
        "rolling_backtest_mean": {
            "folds": int(len(backtest)),
            "mae": float(backtest["mae"].mean()) if not backtest.empty else None,
            "mape": float(backtest["mape"].mean()) if not backtest.empty else None,
        },
        "model_type": type(model.named_steps["model"]).__name__,
    }
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
