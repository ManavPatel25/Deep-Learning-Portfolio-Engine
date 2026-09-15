from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


FEATURE_REGISTRY: dict[str, dict[str, Any]] = {
    "daily_return": {
        "category": "returns",
        "description": "One-day percentage change in the closing price.",
        "lookback": 1,
    },
    "log_return": {
        "category": "returns",
        "description": "Logarithmic return based on the closing price.",
        "lookback": 1,
    },
    "sma": {
        "category": "trend",
        "description": "Simple moving average of the closing price.",
        "lookback": "dynamic",
    },
    "ema": {
        "category": "trend",
        "description": "Exponentially weighted moving average of the closing price.",
        "lookback": "dynamic",
    },
    "rolling_volatility": {
        "category": "volatility",
        "description": "Rolling standard deviation of daily returns.",
        "lookback": "dynamic",
    },
    "downside_volatility": {
        "category": "risk",
        "description": "Downside deviation of returns, capturing adverse volatility.",
        "lookback": "dynamic",
    },
    "rsi": {
        "category": "momentum",
        "description": "Relative strength index over a lookback window.",
        "lookback": "dynamic",
    },
    "macd": {
        "category": "momentum",
        "description": "MACD line, signal line, and histogram.",
        "lookback": "dynamic",
    },
    "relative_strength": {
        "category": "cross_sectional",
        "description": "Relative strength of a ticker compared with the cross-sectional peer basket.",
        "lookback": "dynamic",
    },
    "benchmark_relative_return": {
        "category": "benchmark",
        "description": "Ticker return relative to the market basket return.",
        "lookback": "dynamic",
    },
    "trend_regime": {
        "category": "regime",
        "description": "Bullish, neutral, or bearish trend classification by rolling slope.",
        "lookback": "dynamic",
    },
    "volatility_regime": {
        "category": "regime",
        "description": "Categorical volatility regime based on rolling return dispersion.",
        "lookback": "dynamic",
    },
    "target_1d": {
        "category": "target",
        "description": "One-day forward return target used for supervised learning.",
        "lookback": 1,
    },
    "target_5d": {
        "category": "target",
        "description": "Five-day forward return target used for multi-horizon learning.",
        "lookback": 5,
    },
    "skewness": {
        "category": "risk",
        "description": "Rolling skewness of daily returns, capturing asymmetry in return distribution.",
        "lookback": "dynamic",
    },
    "kurtosis": {
        "category": "risk",
        "description": "Rolling kurtosis of daily returns, capturing tail risk.",
        "lookback": "dynamic",
    },
    "regime_adjusted_signal": {
        "category": "signal",
        "description": "Trend and volatility regime adjusted composite signal.",
        "lookback": "dynamic",
    },
    "composite_alpha_signal": {
        "category": "signal",
        "description": "Composite alpha signal combining cross-sectional and regime features.",
        "lookback": "dynamic",
    },
}


def get_feature_registry() -> dict[str, dict[str, Any]]:
    """Return a metadata registry describing the implemented feature set."""
    return FEATURE_REGISTRY.copy()


def _validate_window(window: int, name: str) -> None:
    if window <= 0:
        raise ValueError(f"{name} must be a positive integer")


def calculate_daily_return(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    """Compute percentage returns from the previous close."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        result["daily_return"] = result.groupby("ticker")[price_column].pct_change()
    else:
        result["daily_return"] = result[price_column].pct_change()
    return result


def calculate_log_return(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    """Compute log returns from the close series."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        result["log_return"] = result.groupby("ticker")[price_column].transform(
            lambda s: np.log(s).diff()
        )
    else:
        result["log_return"] = np.log(result[price_column]).diff()
    return result


def calculate_moving_average(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute a simple moving average for a price series."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        result[f"sma_{window}"] = result.groupby("ticker")[price_column].transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
    else:
        result[f"sma_{window}"] = result[price_column].rolling(window=window, min_periods=window).mean()
    return result


def calculate_ema(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute an exponentially weighted moving average."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        result[f"ema_{window}"] = result.groupby("ticker")[price_column].transform(
            lambda s: s.ewm(span=window, adjust=False).mean()
        )
    else:
        result[f"ema_{window}"] = result[price_column].ewm(span=window, adjust=False).mean()
    return result


def calculate_rolling_return(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute the cumulative return over a rolling lookback window."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        result[f"rolling_return_{window}"] = result.groupby("ticker")[price_column].transform(
            lambda s: s.pct_change().rolling(window=window, min_periods=window).sum()
        )
    else:
        result[f"rolling_return_{window}"] = (
            result[price_column].pct_change().rolling(window=window, min_periods=window).sum()
        )
    return result


def calculate_rolling_volatility(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute rolling volatility using the return series."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)

    if "ticker" in result.columns:
        result[f"rolling_volatility_{window}"] = result.groupby("ticker")["daily_return"].transform(
            lambda s: s.rolling(window=window, min_periods=window).std(ddof=1)
        )
    else:
        result[f"rolling_volatility_{window}"] = (
            result["daily_return"].rolling(window=window, min_periods=window).std(ddof=1)
        )
    return result


def calculate_rsi(df: pd.DataFrame, window: int = 14, price_column: str = "close") -> pd.DataFrame:
    """Compute the Relative Strength Index."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        deltas = result.groupby("ticker")[price_column].transform(lambda s: s.diff())
        gains = deltas.clip(lower=0)
        losses = (-deltas).clip(lower=0)
        avg_gain = gains.groupby(result["ticker"]).transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
        avg_loss = losses.groupby(result["ticker"]).transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
    else:
        deltas = result[price_column].diff()
        gains = deltas.clip(lower=0)
        losses = (-deltas).clip(lower=0)
        avg_gain = gains.rolling(window=window, min_periods=window).mean()
        avg_loss = losses.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    result[f"rsi_{window}"] = rsi
    return result


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9, price_column: str = "close") -> pd.DataFrame:
    """Compute the MACD line, signal line, and histogram."""
    _validate_window(fast, "fast")
    _validate_window(slow, "slow")
    _validate_window(signal, "signal")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        macd_line = result.groupby("ticker")[price_column].transform(
            lambda s: s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
        )
        result["macd"] = macd_line
        result["macd_signal"] = result.groupby("ticker")["macd"].transform(
            lambda s: s.ewm(span=signal, adjust=False).mean()
        )
    else:
        ema_fast = result[price_column].ewm(span=fast, adjust=False).mean()
        ema_slow = result[price_column].ewm(span=slow, adjust=False).mean()
        result["macd"] = ema_fast - ema_slow
        result["macd_signal"] = result["macd"].ewm(span=signal, adjust=False).mean()
    result["macd_hist"] = result["macd"] - result["macd_signal"]
    return result


def calculate_multi_horizon_returns(df: pd.DataFrame, horizons: Sequence[int] = (1, 2, 5), price_column: str = "close") -> pd.DataFrame:
    """Compute multi-horizon return features for several forward lookbacks."""
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")
    result = df.copy()
    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("all horizons must be positive")
        if "ticker" in result.columns:
            result[f"return_{horizon}d"] = result.groupby("ticker")[price_column].transform(
                lambda s: s.pct_change(periods=horizon)
            )
        else:
            result[f"return_{horizon}d"] = result[price_column].pct_change(periods=horizon)
    return result


def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20, k: float = 2.0, price_column: str = "close") -> pd.DataFrame:
    """Compute Bollinger Bands for price normalization and deviation analysis."""
    _validate_window(window, "window")
    if k <= 0:
        raise ValueError("k must be positive")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        rolling_mean = result.groupby("ticker")[price_column].transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
        rolling_std = result.groupby("ticker")[price_column].transform(
            lambda s: s.rolling(window=window, min_periods=window).std(ddof=0)
        )
    else:
        rolling_mean = result[price_column].rolling(window=window, min_periods=window).mean()
        rolling_std = result[price_column].rolling(window=window, min_periods=window).std(ddof=0)

    result[f"bb_middle_{window}"] = rolling_mean
    result[f"bb_upper_{window}"] = rolling_mean + k * rolling_std
    result[f"bb_lower_{window}"] = rolling_mean - k * rolling_std
    return result


def calculate_relative_strength(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute a cross-sectional relative strength score versus the peer basket."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")
    if "ticker" not in df.columns:
        raise ValueError("Relative strength requires a 'ticker' column")

    result = df.copy()
    grouped = result.groupby("date")[price_column]
    market_base = grouped.transform("mean")
    result[f"relative_strength_{window}"] = (
        result.groupby("ticker")[price_column].transform(
            lambda s: s.pct_change().rolling(window=window, min_periods=window).mean()
        )
        - result.groupby("date")[price_column].transform("mean").pct_change().rolling(window=window, min_periods=window).mean()
    )
    return result


def calculate_downside_volatility(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute downside deviation using negative daily returns only."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)

    if "ticker" in result.columns:
        downside = result.groupby("ticker")["daily_return"].transform(
            lambda s: s.clip(lower=None, upper=0).pow(2).rolling(window=window, min_periods=window).mean().pow(0.5)
        )
    else:
        downside = result["daily_return"].clip(upper=0).pow(2).rolling(window=window, min_periods=window).mean().pow(0.5)

    result[f"downside_volatility_{window}"] = downside
    return result


def calculate_trend_regime(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Classify price trend into bullish, neutral, or bearish regimes."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        slope = result.groupby("ticker")[price_column].transform(
            lambda s: s.pct_change().rolling(window=window, min_periods=window).mean()
        )
    else:
        slope = result[price_column].pct_change().rolling(window=window, min_periods=window).mean()

    result["trend_regime"] = pd.Series(pd.NA, index=result.index, dtype="object")
    result.loc[slope > 0.01, "trend_regime"] = "bullish"
    result.loc[(slope <= 0.01) & (slope >= -0.01), "trend_regime"] = "neutral"
    result.loc[slope < -0.01, "trend_regime"] = "bearish"
    return result


def calculate_volatility_regime(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Classify market conditions into low, normal, or high volatility regimes."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)

    if "ticker" in result.columns:
        vol = result.groupby("ticker")["daily_return"].transform(
            lambda s: s.rolling(window=window, min_periods=window).std(ddof=1)
        )
    else:
        vol = result["daily_return"].rolling(window=window, min_periods=window).std(ddof=1)

    thresholds = vol.dropna().quantile([0.33, 0.66]).to_dict()
    result["volatility_regime"] = pd.Series(pd.NA, index=result.index, dtype="object")
    if not thresholds:
        return result
    low_cut = thresholds.get(0.33, np.nan)
    high_cut = thresholds.get(0.66, np.nan)
    if pd.notna(low_cut) and pd.notna(high_cut):
        result.loc[vol <= low_cut, "volatility_regime"] = "low"
        result.loc[(vol > low_cut) & (vol < high_cut), "volatility_regime"] = "normal"
        result.loc[vol >= high_cut, "volatility_regime"] = "high"
    return result


def summarize_feature_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Return a concise quality summary for each feature column."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")

    rows = []
    for column in df.columns:
        series = df[column]
        missing_values = int(series.isna().sum())
        rows.append(
            {
                "column": column,
                "missing_values": missing_values,
                "missing_rate": round(missing_values / len(df), 6) if len(df) else 0.0,
                "dtype": str(series.dtype),
            }
        )
    return pd.DataFrame(rows)


def calculate_benchmark_relative_return(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    """Compute a ticker return relative to the market basket."""
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")
    if "ticker" not in df.columns:
        raise ValueError("Benchmark-relative return requires a 'ticker' column")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)
    market_return = result.groupby("date")["daily_return"].transform("mean")
    result["benchmark_relative_return"] = result["daily_return"] - market_return
    return result


def calculate_skewness(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute the rolling skewness of daily returns."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)

    if "ticker" in result.columns:
        skew = result.groupby("ticker")["daily_return"].transform(
            lambda s: s.rolling(window=window, min_periods=window).skew()
        )
    else:
        skew = result["daily_return"].rolling(window=window, min_periods=window).skew()
    result[f"skewness_{window}"] = skew
    return result


def calculate_kurtosis(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute the rolling kurtosis of daily returns."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "daily_return" not in result.columns:
        result = calculate_daily_return(result, price_column=price_column)

    if "ticker" in result.columns:
        kurt = result.groupby("ticker")["daily_return"].transform(
            lambda s: s.rolling(window=window, min_periods=window).kurt()
        )
    else:
        kurt = result["daily_return"].rolling(window=window, min_periods=window).kurt()
    result[f"kurtosis_{window}"] = kurt
    return result


def calculate_regime_adjusted_signal(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    """Blend signal strength with trend and volatility regime adjustments."""
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "trend_regime" not in result.columns:
        result = calculate_trend_regime(result, window=10, price_column=price_column)
    if "volatility_regime" not in result.columns:
        result = calculate_volatility_regime(result, window=10, price_column=price_column)

    signal = result.get(f"{price_column}_zscore_20")
    if signal is None:
        signal = result[price_column].pct_change().fillna(0.0)

    trend_weight = result["trend_regime"].map({"bullish": 1.2, "neutral": 1.0, "bearish": 0.8}).fillna(1.0)
    vol_weight = result["volatility_regime"].map({"low": 1.1, "normal": 1.0, "high": 0.9}).fillna(1.0)
    result["regime_adjusted_signal"] = signal * trend_weight * vol_weight
    return result


def calculate_composite_alpha_signal(df: pd.DataFrame, price_column: str = "close") -> pd.DataFrame:
    """Combine benchmark-relative return, momentum, and regime strength into a single alpha score."""
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "benchmark_relative_return" not in result.columns:
        result = calculate_benchmark_relative_return(result, price_column=price_column)
    if "relative_strength_5" not in result.columns:
        if "ticker" in result.columns:
            result = calculate_relative_strength(result, window=5, price_column=price_column)
    if "regime_adjusted_signal" not in result.columns:
        result = calculate_regime_adjusted_signal(result, price_column=price_column)

    alpha = result.get("benchmark_relative_return", 0.0).fillna(0.0)
    strength = result.get("relative_strength_5", 0.0).fillna(0.0)
    regime = result.get("regime_adjusted_signal", 0.0).fillna(0.0)
    result["composite_alpha_signal"] = 0.5 * alpha + 0.3 * strength + 0.2 * regime
    return result


def rank_features(df: pd.DataFrame, target_columns: Sequence[str] | None = None, top_n: int | None = None) -> pd.DataFrame:
    """Rank feature columns by strength of association to target columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_columns is None:
        target_columns = [col for col in numeric_cols if col.startswith("target_")]
    if not target_columns:
        target_columns = [numeric_cols[0]] if numeric_cols else []

    ranking_rows = []
    for column in numeric_cols:
        if column in target_columns:
            continue
        score = 0.0
        for target in target_columns:
            if target not in df.columns:
                continue
            corr = df[[column, target]].dropna().corr().iloc[0, 1]
            score = max(score, abs(float(corr)) if pd.notna(corr) else 0.0)
        ranking_rows.append({"feature": column, "score": score})

    ranked = pd.DataFrame(ranking_rows).sort_values("score", ascending=False).reset_index(drop=True)
    if top_n is not None and top_n > 0:
        ranked = ranked.head(top_n)
    return ranked


def build_target_matrix(df: pd.DataFrame, horizons: Sequence[int] = (1, 3, 5), price_column: str = "close") -> pd.DataFrame:
    """Create a target matrix with one or more forward-return targets."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("all horizons must be positive")
        target_name = f"target_{horizon}d"
        if "ticker" in result.columns:
            result[target_name] = result.groupby("ticker")[price_column].transform(
                lambda s: s.pct_change(periods=horizon).shift(-horizon)
            )
        else:
            result[target_name] = result[price_column].pct_change(periods=horizon).shift(-horizon)

    result["target_up_down_1d"] = np.where(result.get("target_1d", 0.0) >= 0, 1, 0)
    return result


def build_factor_taxonomy() -> dict[str, list[str]]:
    """Return a structured taxonomy for feature families used by the engine."""
    return {
        "returns": ["daily_return", "log_return", "return_1d", "return_2d", "return_5d", "benchmark_relative_return"],
        "trend": ["sma_3", "sma_5", "ema_3", "ema_5", "rolling_return_5", "trend_regime"],
        "momentum": ["rsi_14", "macd", "macd_signal", "macd_hist", "relative_strength_5"],
        "volatility": ["rolling_volatility_5", "rolling_volatility_10", "downside_volatility_10", "volatility_regime"],
        "risk": ["skewness_20", "kurtosis_20"],
        "signal": ["regime_adjusted_signal", "composite_alpha_signal"],
        "target": ["target_1d", "target_3d", "target_5d", "target_up_down_1d"],
    }


def calculate_feature_drift(df: pd.DataFrame, feature_columns: Sequence[str], baseline: pd.DataFrame | None = None) -> dict[str, float]:
    """Measure drift for a set of feature columns from a baseline or reference distribution."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not feature_columns:
        return {}

    summary: dict[str, float] = {}
    for column in feature_columns:
        if column not in df.columns:
            continue
        series = df[column].dropna()
        if series.empty:
            summary[column] = 0.0
            continue
        ref = baseline[column].dropna() if baseline is not None and column in baseline.columns else series
        if ref.empty:
            summary[column] = 0.0
            continue
        summary[column] = float(abs(series.mean() - ref.mean()) / (ref.std(ddof=0) + 1e-9))
    return summary


def audit_feature_pipeline(df: pd.DataFrame, target_columns: Sequence[str] | None = None) -> dict[str, Any]:
    """Return metadata describing the health of the feature pipeline."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")

    if target_columns is None:
        target_columns = [col for col in df.columns if col.startswith("target_")]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    constant_columns = [col for col in numeric_cols if df[col].nunique(dropna=True) <= 1]
    missing_by_column = {col: int(df[col].isna().sum()) for col in numeric_cols}
    warnings = []
    if constant_columns:
        warnings.append(f"Constant columns detected: {', '.join(constant_columns)}")
    if any(missing_by_column.values()):
        warnings.append("Missing values detected in numeric columns")

    return {
        "feature_count": len(numeric_cols),
        "target_columns": list(target_columns),
        "constant_columns": constant_columns,
        "missing_by_column": missing_by_column,
        "warnings": warnings,
    }


def calculate_price_zscore(df: pd.DataFrame, window: int = 20, price_column: str = "close") -> pd.DataFrame:
    """Compute a rolling z-score for the price series."""
    _validate_window(window, "window")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    result = df.copy()
    if "ticker" in result.columns:
        rolling_mean = result.groupby("ticker")[price_column].transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
        rolling_std = result.groupby("ticker")[price_column].transform(
            lambda s: s.rolling(window=window, min_periods=window).std(ddof=0)
        )
    else:
        rolling_mean = result[price_column].rolling(window=window, min_periods=window).mean()
        rolling_std = result[price_column].rolling(window=window, min_periods=window).std(ddof=0)

    result[f"{price_column}_zscore_{window}"] = (result[price_column] - rolling_mean) / rolling_std.replace(0, np.nan)
    return result


def build_feature_matrix(
    df: pd.DataFrame,
    windows: Sequence[int] = (3, 5, 10, 20),
    target_horizon: int = 1,
    target_horizons: Sequence[int] | None = None,
    price_column: str = "close",
) -> pd.DataFrame:
    """Build a full feature matrix with no lookahead leakage for model training."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")
    if target_horizon <= 0:
        raise ValueError("target_horizon must be positive")
    if price_column not in df.columns:
        raise ValueError(f"Price column '{price_column}' not found")

    if target_horizons is None:
        target_horizons = (target_horizon,)
    ordered_horizons = tuple(int(h) for h in target_horizons)
    if not ordered_horizons or any(h <= 0 for h in ordered_horizons):
        raise ValueError("target_horizons must contain only positive integers")

    result = df.copy()
    result = calculate_daily_return(result, price_column)
    result = calculate_log_return(result, price_column)
    result = calculate_multi_horizon_returns(result, horizons=(1, 2, 5), price_column=price_column)
    for window in windows:
        result = calculate_moving_average(result, window=window, price_column=price_column)
        result = calculate_ema(result, window=window, price_column=price_column)
        result = calculate_rolling_return(result, window=window, price_column=price_column)
        result = calculate_rolling_volatility(result, window=window, price_column=price_column)
        result = calculate_bollinger_bands(result, window=window, price_column=price_column)
        result = calculate_price_zscore(result, window=window, price_column=price_column)

    if "ticker" in result.columns:
        result = calculate_relative_strength(result, window=5, price_column=price_column)
    result = calculate_trend_regime(result, window=10, price_column=price_column)
    result = calculate_downside_volatility(result, window=10, price_column=price_column)
    result = calculate_volatility_regime(result, window=10, price_column=price_column)
    result = calculate_rsi(result, window=14, price_column=price_column)
    result = calculate_macd(result, fast=12, slow=26, signal=9, price_column=price_column)

    for horizon in ordered_horizons:
        target_name = f"target_{horizon}d"
        if "ticker" in result.columns:
            result[target_name] = result.groupby("ticker")[price_column].transform(
                lambda s: s.pct_change(periods=horizon).shift(-horizon)
            )
        else:
            result[target_name] = result[price_column].pct_change(periods=horizon).shift(-horizon)

    return result


def select_features_for_model(
    df: pd.DataFrame,
    target_columns: Sequence[str] | None = None,
    max_correlation: float = 0.95,
    drop_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Select a clean, model-ready feature set by removing metadata, constant columns, and highly correlated features."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty")

    excluded = {"date", "datetime", "timestamp", "ticker"}
    if drop_columns is not None:
        excluded.update(drop_columns)
    if target_columns is None:
        target_columns = [col for col in df.columns if col.startswith("target_")]
    selected = df.copy()
    for column in list(selected.columns):
        if column in excluded or column in set(target_columns):
            continue
        if selected[column].nunique(dropna=True) <= 1:
            selected = selected.drop(columns=[column])

    keep = []
    for column in selected.columns:
        if column in excluded or column in set(target_columns):
            continue
        keep.append(column)

    candidate_columns = list(keep)
    retained = []
    for column in candidate_columns:
        if not retained:
            retained.append(column)
            continue
        corr = selected[[column] + retained].corr(numeric_only=True).loc[column, retained]
        if (corr.abs() > max_correlation).any():
            continue
        retained.append(column)

    selected = selected.loc[:, retained + [target for target in target_columns if target in selected.columns]]

    for column in list(selected.columns):
        if column in excluded:
            selected = selected.drop(columns=[column])

    if target_columns:
        for target in target_columns:
            if target in selected.columns:
                continue
            selected[target] = df[target]

    return selected


__all__ = [
    "calculate_daily_return",
    "calculate_log_return",
    "calculate_moving_average",
    "calculate_ema",
    "calculate_multi_horizon_returns",
    "calculate_rolling_return",
    "calculate_rolling_volatility",
    "calculate_rsi",
    "calculate_macd",
    "calculate_benchmark_relative_return",
    "calculate_bollinger_bands",
    "calculate_composite_alpha_signal",
    "calculate_downside_volatility",
    "calculate_kurtosis",
    "calculate_relative_strength",
    "calculate_regime_adjusted_signal",
    "calculate_skewness",
    "calculate_trend_regime",
    "calculate_volatility_regime",
    "calculate_price_zscore",
    "audit_feature_pipeline",
    "build_factor_taxonomy",
    "build_feature_matrix",
    "build_target_matrix",
    "calculate_feature_drift",
    "get_feature_registry",
    "rank_features",
    "summarize_feature_quality",
    "select_features_for_model",
]
