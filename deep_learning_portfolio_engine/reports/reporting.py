"""Export reproducible model-tournament summaries and result tables."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def write_model_tournament_report(result: Any, output_path: str | Path) -> dict[str, Path]:
    """Write JSON metadata, validation leaderboard, and held-out predictions."""
    required_attributes = (
        "winner",
        "leaderboard",
        "test_predictions",
        "test_metrics",
        "feature_columns",
    )
    missing = [attribute for attribute in required_attributes if not hasattr(result, attribute)]
    if missing:
        raise TypeError(f"result is missing required attributes: {missing}")
    if not isinstance(result.leaderboard, pd.DataFrame):
        raise TypeError("result.leaderboard must be a pandas DataFrame")
    if not isinstance(result.test_predictions, pd.DataFrame):
        raise TypeError("result.test_predictions must be a pandas DataFrame")

    path = Path(output_path)
    if path.suffix.lower() != ".json":
        raise ValueError("output_path must have a .json extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_path = path.with_name(f"{path.stem}_leaderboard.csv")
    predictions_path = path.with_name(f"{path.stem}_test_predictions.csv")

    result.leaderboard.to_csv(leaderboard_path, index=False)
    result.test_predictions.to_csv(predictions_path, index=False)
    prediction_dates = pd.to_datetime(result.test_predictions["date"], errors="coerce")
    leaderboard = [
        {key: _json_value(value) for key, value in row.items()}
        for row in result.leaderboard.to_dict(orient="records")
    ]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "winner": result.winner,
        "feature_columns": list(result.feature_columns),
        "validation_leaderboard": leaderboard,
        "test_period": {
            "start": prediction_dates.min().isoformat() if not prediction_dates.empty else None,
            "end": prediction_dates.max().isoformat() if not prediction_dates.empty else None,
        },
        "test_metrics": {
            key: _json_value(value) for key, value in result.test_metrics.items()
        },
        "files": {
            "leaderboard": leaderboard_path.name,
            "test_predictions": predictions_path.name,
        },
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "report": path,
        "leaderboard": leaderboard_path,
        "test_predictions": predictions_path,
    }
