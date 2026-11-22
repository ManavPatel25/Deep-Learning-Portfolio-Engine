import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from deep_learning_portfolio_engine.reports import write_model_tournament_report


def test_report_writes_json_leaderboard_and_test_predictions(tmp_path):
    result = SimpleNamespace(
        winner="gradient_boosting",
        leaderboard=pd.DataFrame(
            {
                "model": ["gradient_boosting"],
                "validation_net_sharpe": [1.2],
            }
        ),
        test_predictions=pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02"]),
                "ticker": ["AAA"],
                "signal": [0.01],
                "asset_return": [0.02],
            }
        ),
        test_metrics={"net_sharpe_ratio": 0.8, "optional_ratio": np.nan},
        feature_columns=("feature_a", "feature_b"),
    )

    files = write_model_tournament_report(result, tmp_path / "run.json")

    report = json.loads(files["report"].read_text(encoding="utf-8"))
    assert report["winner"] == "gradient_boosting"
    assert report["test_metrics"]["optional_ratio"] is None
    assert report["test_period"] == {
        "start": "2024-01-02T00:00:00",
        "end": "2024-01-02T00:00:00",
    }
    assert pd.read_csv(files["leaderboard"]).loc[0, "model"] == "gradient_boosting"
    assert pd.read_csv(files["test_predictions"]).loc[0, "ticker"] == "AAA"


def test_report_rejects_non_json_output_path(tmp_path):
    result = SimpleNamespace(
        winner="model",
        leaderboard=pd.DataFrame({"model": ["model"]}),
        test_predictions=pd.DataFrame({"date": pd.to_datetime(["2024-01-02"])}),
        test_metrics={},
        feature_columns=(),
    )

    with pytest.raises(ValueError, match=".json"):
        write_model_tournament_report(result, tmp_path / "report.txt")
