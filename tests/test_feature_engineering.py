import numpy as np
import pandas as pd

from deep_learning_portfolio_engine.features import (
    audit_feature_pipeline,
    build_factor_taxonomy,
    build_feature_matrix,
    build_target_matrix,
    calculate_benchmark_relative_return,
    calculate_bollinger_bands,
    calculate_composite_alpha_signal,
    calculate_daily_return,
    calculate_downside_volatility,
    calculate_ema,
    calculate_feature_drift,
    calculate_kurtosis,
    calculate_log_return,
    calculate_macd,
    calculate_moving_average,
    calculate_multi_horizon_returns,
    calculate_price_zscore,
    calculate_regime_adjusted_signal,
    calculate_relative_strength,
    calculate_rolling_return,
    calculate_rolling_volatility,
    calculate_rsi,
    calculate_skewness,
    calculate_trend_regime,
    calculate_volatility_regime,
    get_feature_registry,
    rank_features,
    select_features_for_model,
    summarize_feature_quality,
)

import numpy as np
import pandas as pd


def _sample_frame():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=12, freq="D"),
            "ticker": ["AAPL"] * 12,
            "close": [10.0, 11.0, 12.0, 11.5, 12.5, 13.0, 12.0, 14.0, 15.0, 16.0, 15.5, 17.0],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210],
        }
    )


def test_daily_return_matches_pct_change():
    df = _sample_frame()
    result = calculate_daily_return(df)
    expected = df["close"].pct_change().to_numpy()
    np.testing.assert_allclose(result["daily_return"].to_numpy()[1:], expected[1:])


def test_log_return_computes_log_diff():
    df = _sample_frame()
    result = calculate_log_return(df)
    expected = np.log(df["close"]).diff().to_numpy()
    np.testing.assert_allclose(result["log_return"].to_numpy()[1:], expected[1:])


def test_moving_average_and_ema_works():
    df = _sample_frame()
    result = calculate_moving_average(df, window=3)
    result = calculate_ema(result, window=3)
    assert "sma_3" in result.columns
    assert "ema_3" in result.columns
    assert result["sma_3"].iloc[2] == 11.0
    assert np.isfinite(result["ema_3"]).all()


def test_rolling_return_and_volatility_are_valid():
    df = _sample_frame()
    result = calculate_rolling_return(df, window=3)
    result = calculate_rolling_volatility(result, window=3)
    assert "rolling_return_3" in result.columns
    assert "rolling_volatility_3" in result.columns
    assert (result["rolling_volatility_3"].dropna() >= 0).all()


def test_rsi_bounds():
    df = _sample_frame()
    result = calculate_rsi(df, window=14)
    values = result["rsi_14"].dropna()
    assert (values >= 0).all()
    assert (values <= 100).all()


def test_macd_outputs_expected_columns():
    df = _sample_frame()
    result = calculate_macd(df, fast=3, slow=6, signal=3)
    assert {"macd", "macd_signal", "macd_hist"}.issubset(result.columns)
    assert result["macd"].notna().any()


def test_bollinger_and_zscore_features_are_created():
    df = _sample_frame()
    result = calculate_bollinger_bands(df, window=3)
    result = calculate_price_zscore(result, window=3)
    assert {"bb_middle_3", "bb_upper_3", "bb_lower_3", "close_zscore_3"}.issubset(result.columns)


def test_build_feature_matrix_includes_all_features_and_target():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D").tolist() * 2,
            "ticker": ["AAPL"] * 10 + ["MSFT"] * 10,
            "close": [10, 11, 12, 13, 14, 15, 16, 15, 17, 18] + [20, 21, 22, 23, 22, 21, 20, 21, 22, 23],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190] * 2,
        }
    )
    result = build_feature_matrix(df)
    assert {"daily_return", "log_return", "sma_5", "ema_5", "rolling_return_5", "rolling_volatility_5", "rsi_14", "macd", "target_1d"}.issubset(result.columns)
    assert result.groupby("ticker").size().nunique() == 1


def test_multihorizon_and_relative_strength_features():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D").tolist() * 2,
            "ticker": ["AAPL"] * 8 + ["MSFT"] * 8,
            "close": [10, 11, 12, 13, 14, 15, 16, 17] + [8, 9, 10, 12, 13, 14, 15, 16],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170] * 2,
        }
    )

    result = calculate_multi_horizon_returns(df, horizons=(2, 3))
    result = calculate_relative_strength(result, window=3)
    result = calculate_volatility_regime(result, window=3)

    assert {"return_2d", "return_3d"}.issubset(result.columns)
    assert "relative_strength_3" in result.columns
    assert "volatility_regime" in result.columns
    assert set(result["volatility_regime"].dropna().unique()).issubset({"low", "normal", "high"})


def test_feature_registry_contains_metadata():
    registry = get_feature_registry()
    assert "daily_return" in registry
    assert registry["daily_return"]["category"] == "returns"
    assert "description" in registry["daily_return"]


def test_trend_regime_and_downside_volatility_are_created():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=12, freq="D").tolist() * 2,
            "ticker": ["AAPL"] * 12 + ["MSFT"] * 12,
            "close": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] + [9, 10, 11, 12, 11, 10, 9, 10, 11, 12, 13, 14],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210] * 2,
        }
    )
    result = calculate_trend_regime(df, window=5)
    result = calculate_downside_volatility(result, window=5)
    assert "trend_regime" in result.columns
    assert "downside_volatility_5" in result.columns
    assert set(result["trend_regime"].dropna().unique()).issubset({"bullish", "neutral", "bearish"})


def test_feature_quality_summary_reports_metrics():
    df = build_feature_matrix(_sample_frame())
    summary = summarize_feature_quality(df)
    assert isinstance(summary, pd.DataFrame)
    assert {"column", "missing_values", "missing_rate", "dtype"}.issubset(summary.columns)
    assert not summary.empty


def test_build_feature_matrix_supports_multiple_target_horizons():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D").tolist() * 2,
            "ticker": ["AAPL"] * 10 + ["MSFT"] * 10,
            "close": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19] + [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190] * 2,
        }
    )
    result = build_feature_matrix(df, target_horizons=(1, 5))
    assert {"target_1d", "target_5d"}.issubset(result.columns)
    assert result["target_5d"].notna().any()


def test_select_features_for_model_drops_metadata_and_constant_columns():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "ticker": ["AAPL"] * 8,
            "constant_feature": [1, 1, 1, 1, 1, 1, 1, 1],
            "signal_a": [1, 2, 3, 4, 5, 6, 7, 8],
            "signal_b": [2, 4, 6, 8, 10, 12, 14, 16],
            "signal_c": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    selected = select_features_for_model(df, max_correlation=0.95)
    assert "date" not in selected.columns
    assert "ticker" not in selected.columns
    assert "constant_feature" not in selected.columns
    assert {"signal_a", "signal_b", "signal_c"}.issubset(selected.columns) or {"signal_a", "signal_c"}.issubset(selected.columns)


def test_risk_adjusted_and_regime_features_and_feature_ranking():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "ticker": ["AAPL"] * 10,
            "close": [10, 11, 12, 13, 12, 13, 14, 15, 16, 17],
            "volume": [100, 110, 120, 130, 125, 135, 145, 150, 155, 160],
        }
    )
    result = calculate_skewness(df)
    result = calculate_kurtosis(result)
    result = calculate_regime_adjusted_signal(result)
    ranked = rank_features(result, target_columns=["target_1d"] if "target_1d" in result.columns else [])
    assert "skewness_20" in result.columns
    assert "kurtosis_20" in result.columns
    assert "regime_adjusted_signal" in result.columns
    assert isinstance(ranked, pd.DataFrame)
    assert not ranked.empty


def test_target_matrix_and_pipeline_audit_are_generated():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=12, freq="D"),
            "ticker": ["AAPL"] * 12,
            "close": [10, 11, 12, 13, 14, 15, 16, 17, 16, 18, 19, 20],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210],
        }
    )
    target_df = build_target_matrix(df, horizons=(1, 3, 5))
    audit = audit_feature_pipeline(target_df)
    assert {"target_1d", "target_3d", "target_5d"}.issubset(target_df.columns)
    assert isinstance(audit, dict)
    assert "warnings" in audit
    assert "constant_columns" in audit


def test_advanced_phase2_assets_are_available():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=12, freq="D").tolist() * 2,
            "ticker": ["AAPL"] * 12 + ["MSFT"] * 12,
            "close": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] + [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            "volume": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210] * 2,
        }
    )
    result = calculate_benchmark_relative_return(df)
    result = calculate_composite_alpha_signal(result)
    drift = calculate_feature_drift(result, feature_columns=["close", "daily_return"])
    taxonomy = build_factor_taxonomy()
    assert "benchmark_relative_return" in result.columns
    assert "composite_alpha_signal" in result.columns
    assert isinstance(drift, dict)
    assert "trend" in taxonomy
    assert "returns" in taxonomy
