from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence, Union

import pandas as pd
import yfinance as yf
import exchange_calendars as xcals

PathLike = Union[str, Path]
SUPPORTED_EXTENSIONS = {".csv", ".parquet"}
PRICE_COLUMNS = ("open", "high", "low", "close")
NUMERIC_COLUMNS = (*PRICE_COLUMNS, "adj_close", "volume")


def _normalize_column_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name.lower()


def _find_date_column(columns: list[str]) -> str | None:
    normalized = {col: _normalize_column_name(col) for col in columns}
    for original, norm in normalized.items():
        if norm in {"date", "datetime", "timestamp", "time"}:
            return original
    return None


def _coerce_date_column(data: pd.DataFrame, date_col: str) -> pd.DataFrame:
    parsed = pd.to_datetime(data[date_col], errors="coerce", utc=True)
    if parsed.isna().any():
        raise ValueError(f"Column '{date_col}' contains invalid date values")
    data = data.copy()
    data["date"] = parsed.dt.tz_localize(None)
    return data


def preprocess_market_data(
    data: pd.DataFrame,
    fill_method: str | None = "forward",
    outlier_zscore: float = 8.0,
    required_columns: Sequence[str] | None = None,
    expected_frequency: str | pd.DateOffset | None = None,
    remove_non_trading_days: bool = False,
    stale_window: int = 5,
    exchange_calendar: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean market data and return the processed frame with an audit summary."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("Market data is empty")
    if fill_method not in {None, "forward", "interpolate"}:
        raise ValueError("fill_method must be None, 'forward', or 'interpolate'")
    if outlier_zscore <= 0:
        raise ValueError("outlier_zscore must be positive")
    if stale_window < 1:
        raise ValueError("stale_window must be a positive integer")

    result = data.copy()
    audit = {"input_rows": len(result), "duplicates_removed": 0, "rows_removed": 0,
             "missing_values_filled": 0, "invalid_rows_removed": 0, "outliers_flagged": 0,
             "anomalies_flagged": 0, "non_trading_rows_removed": 0, "frequency_gaps": 0,
             "stale_prices": 0, "quality_warnings": 0,
             "non_trading_days_flagged": 0}
    result.columns = [_normalize_column_name(str(column)) for column in result.columns]
    date_col = _find_date_column(list(result.columns))
    if date_col is None:
        raise ValueError("No date column found")
    result = _coerce_date_column(result, date_col)
    if date_col != "date":
        result = result.drop(columns=[date_col])

    if "ticker" in result:
        result["ticker"] = result["ticker"].astype(str).str.strip().str.upper()

    result = result.sort_values(["ticker", "date"] if "ticker" in result else ["date"])

    for column in NUMERIC_COLUMNS:
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    before = len(result)
    duplicate_keys = ["date", "ticker"] if "ticker" in result else ["date"]
    result["_completeness"] = result.notna().sum(axis=1)
    result = result.sort_values(duplicate_keys + ["_completeness"], ascending=[True] * len(duplicate_keys) + [False])
    result = result.drop_duplicates(subset=duplicate_keys, keep="first")
    result = result.drop(columns=["_completeness"])
    audit["duplicates_removed"] = before - len(result)

    invalid = pd.Series(False, index=result.index)
    for column in PRICE_COLUMNS:
        if column in result:
            invalid |= result[column].le(0)
    if "volume" in result:
        invalid |= result["volume"].lt(0)
    available_prices = [column for column in PRICE_COLUMNS if column in result]
    if {"high", "low"}.issubset(result.columns):
        invalid |= result["high"].lt(result["low"])
    if {"open", "high"}.issubset(result.columns):
        invalid |= result["open"].gt(result["high"])
    if {"close", "high"}.issubset(result.columns):
        invalid |= result["close"].gt(result["high"])
    if {"open", "low"}.issubset(result.columns):
        invalid |= result["open"].lt(result["low"])
    if {"close", "low"}.issubset(result.columns):
        invalid |= result["close"].lt(result["low"])
    audit["invalid_rows_removed"] = int(invalid.sum())
    result = result.loc[~invalid].copy()

    if required_columns is not None:
        normalized_required = {_normalize_column_name(str(col)) for col in required_columns}
        missing = sorted(normalized_required - set(result.columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    if remove_non_trading_days:
        if exchange_calendar is None:
            non_trading_mask = result["date"].dt.dayofweek.isin([5, 6])
        else:
            try:
                calendar = xcals.get_calendar(exchange_calendar)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Unknown exchange calendar: {exchange_calendar!r}") from exc
            start_date = result["date"].min().date()
            end_date = result["date"].max().date()
            sessions = calendar.sessions_in_range(start_date, end_date)
            valid_dates = pd.DatetimeIndex(sessions).tz_localize(None).normalize()
            non_trading_mask = ~result["date"].dt.normalize().isin(valid_dates)
        audit["non_trading_days_flagged"] = int(non_trading_mask.sum())
        audit["non_trading_rows_removed"] = int(non_trading_mask.sum())
        result = result.loc[~non_trading_mask].copy()

    fill_columns = [column for column in (*available_prices, "volume") if column in result]
    if fill_method == "forward" and fill_columns:
        missing_before = int(result[fill_columns].isna().sum().sum())
        group_columns = ["ticker"] if "ticker" in result else []
        result[fill_columns] = result.groupby(group_columns, sort=False)[fill_columns].ffill() if group_columns else result[fill_columns].ffill()
        audit["missing_values_filled"] = missing_before - int(result[fill_columns].isna().sum().sum())
    elif fill_method == "interpolate" and fill_columns:
        missing_before = int(result[fill_columns].isna().sum().sum())
        result[fill_columns] = result.groupby("ticker", sort=False)[fill_columns].transform(lambda group: group.interpolate()) if "ticker" in result else result[fill_columns].interpolate()
        audit["missing_values_filled"] = missing_before - int(result[fill_columns].isna().sum().sum())

    if "close" in result:
        result["return"] = result.groupby("ticker", sort=False)["close"].pct_change() if "ticker" in result else result["close"].pct_change()
    else:
        result["return"] = pd.NA
    result["outlier_flag"] = result["return"].abs().gt(outlier_zscore * result["return"].std())
    audit["outliers_flagged"] = int(result["outlier_flag"].sum())
    result["anomaly_flag"] = False
    if "return" in result:
        result["anomaly_flag"] = result["return"].abs().gt(0.5)
    audit["anomalies_flagged"] = int(result["anomaly_flag"].sum())

    result["frequency_gap_flag"] = False
    if expected_frequency is not None:
        if isinstance(expected_frequency, str):
            try:
                freq = pd.tseries.frequencies.to_offset(expected_frequency)
            except ValueError as exc:
                raise ValueError(f"Invalid expected_frequency: {expected_frequency!r}") from exc
        elif isinstance(expected_frequency, pd.DateOffset):
            freq = expected_frequency
        else:
            raise TypeError("expected_frequency must be a string or pandas DateOffset")
        try:
            expected_delta = pd.Timedelta(freq.nanos, unit="ns")
        except (AttributeError, ValueError) as exc:
            raise ValueError("expected_frequency must be a fixed interval") from exc

        group_columns = ["ticker"] if "ticker" in result else []
        if group_columns:
            result["_date_diff"] = result.groupby("ticker", sort=False)["date"].diff()
        else:
            result["_date_diff"] = result["date"].diff()
        result["frequency_gap_flag"] = result["_date_diff"].gt(expected_delta)
        result = result.drop(columns=["_date_diff"])
        audit["frequency_gaps"] = int(result["frequency_gap_flag"].sum())

    result["stale_price_flag"] = False
    if "close" in result:
        group_columns = ["ticker"] if "ticker" in result else []
        if group_columns:
            result["_close_unchanged"] = result.groupby("ticker", sort=False)["close"].transform(
                lambda x: x.eq(x.shift()).rolling(window=stale_window, min_periods=stale_window).sum().ge(stale_window)
            )
        else:
            result["_close_unchanged"] = result["close"].eq(result["close"].shift()).rolling(window=stale_window, min_periods=stale_window).sum().ge(stale_window)
        result["stale_price_flag"] = result["_close_unchanged"].fillna(False).astype(bool)
        result = result.drop(columns=["_close_unchanged"])
        audit["stale_prices"] = int(result["stale_price_flag"].sum())

    result["data_quality_score"] = 100
    penalty_flags = ["anomaly_flag", "outlier_flag", "stale_price_flag", "frequency_gap_flag"]
    for flag in penalty_flags:
        if flag in result:
            result["data_quality_score"] -= result[flag].astype(int)
    result["data_quality_score"] = result["data_quality_score"].clip(lower=0, upper=100)
    audit["quality_warnings"] = int((result["data_quality_score"] < 100).sum())

    result = result.sort_values(["ticker", "date"] if "ticker" in result else ["date"]).reset_index(drop=True)
    audit["rows_removed"] = audit["input_rows"] - len(result)
    return result, audit


def load_market_data(path: PathLike) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}'. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
    else:
        data = pd.read_parquet(path)

    if data.empty:
        raise ValueError(f"File contains no data: {path}")

    data.columns = [_normalize_column_name(str(col)) for col in data.columns]

    date_col = _find_date_column(list(data.columns))
    if date_col is None:
        raise ValueError(
            "No date column found. Expected one of: date, datetime, timestamp, time"
        )

    data = _coerce_date_column(data, date_col)
    if date_col != "date":
        data = data.drop(columns=[date_col])

    data = data.sort_values(["ticker", "date"] if "ticker" in data else ["date"]).reset_index(drop=True)
    return data


def save_market_data(data: pd.DataFrame, path: PathLike) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("Cannot save empty DataFrame")
    if "date" not in data.columns:
        raise ValueError("DataFrame must contain a 'date' column")

    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}'. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if not pd.api.types.is_datetime64_any_dtype(data["date"]):
        raise TypeError("Column 'date' must be datetime64 dtype")

    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".csv":
        data.to_csv(path, index=False)
    else:
        data.to_parquet(path, index=False)


def download_corporate_actions(
    tickers: str | Sequence[str],
    start: str,
    end: str | None = None,
    output_path: PathLike | None = None,
) -> pd.DataFrame:
    """Download dividend and split events from Yahoo Finance."""
    ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)
    if not ticker_list:
        raise ValueError("tickers must contain at least one ticker symbol")

    start_dt = pd.to_datetime(start, errors="coerce")
    if pd.isna(start_dt):
        raise ValueError(f"Invalid start date: {start!r}")
    if end is not None:
        end_dt = pd.to_datetime(end, errors="coerce")
        if pd.isna(end_dt):
            raise ValueError(f"Invalid end date: {end!r}")
        if end_dt < start_dt:
            raise ValueError("end date must be on or after start date")

    frames: list[pd.DataFrame] = []
    for ticker in ticker_list:
        history = yf.Ticker(ticker).history(
            start=start, end=end, auto_adjust=False, actions=True
        )
        if history.empty:
            continue
        actions = history.reset_index()
        date_col = _find_date_column([str(column) for column in actions.columns])
        if date_col is None and "index" in actions.columns:
            date_col = "index"
        if date_col is None:
            raise ValueError(f"Corporate-action data for {ticker} has no date column")
        actions.columns = [_normalize_column_name(str(column)) for column in actions.columns]
        actions = _coerce_date_column(actions, _normalize_column_name(date_col))
        dividends = actions["dividends"] if "dividends" in actions else pd.Series(0, index=actions.index)
        splits = actions["stock_splits"] if "stock_splits" in actions else pd.Series(0, index=actions.index)
        action_frame = pd.DataFrame(
            {
                "date": actions["date"],
                "ticker": str(ticker).strip().upper(),
                "dividends": pd.to_numeric(dividends, errors="coerce").fillna(0),
                "stock_splits": pd.to_numeric(splits, errors="coerce").fillna(0),
            }
        )
        frames.append(action_frame)

    if not frames:
        raise ValueError("Downloaded corporate-action data is empty")
    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["ticker", "date"]).reset_index(drop=True)
    if output_path is not None:
        save_market_data(result, output_path)
    return result


def validate_temporal_split(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    date_column: str = "date",
) -> None:
    """Reject train/test datasets that overlap or are not chronologically ordered."""
    for name, data in (("train_data", train_data), ("test_data", test_data)):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if data.empty:
            raise ValueError(f"{name} must not be empty")
        if date_column not in data.columns:
            raise ValueError(f"{name} must contain '{date_column}'")
        dates = pd.to_datetime(data[date_column], errors="coerce", utc=True)
        if dates.isna().any():
            raise ValueError(f"{name} contains invalid dates")

    train_dates = pd.to_datetime(train_data[date_column], utc=True)
    test_dates = pd.to_datetime(test_data[date_column], utc=True)
    if train_dates.max() >= test_dates.min():
        raise ValueError("train_data must end before test_data begins")


def download_market_data(
    tickers: str | Sequence[str],
    start: str,
    end: str | None = None,
    output_path: PathLike | None = None,
) -> pd.DataFrame:
    """Download daily Yahoo Finance prices; ``end=None`` requests latest available data."""
    if isinstance(tickers, str):
        ticker_list = [tickers]
    else:
        ticker_list = list(tickers)

    if not ticker_list:
        raise ValueError("tickers must contain at least one ticker symbol")

    start_dt = pd.to_datetime(start, errors="coerce")
    if pd.isna(start_dt):
        raise ValueError(f"Invalid start date: {start!r}")

    end_dt = None
    if end is not None:
        end_dt = pd.to_datetime(end, errors="coerce")
        if pd.isna(end_dt):
            raise ValueError(f"Invalid end date: {end!r}")
        if end_dt < start_dt:
            raise ValueError("end date must be on or after start date")

    raw = yf.download(
        tickers=ticker_list,
        start=start,
        end=end,
        group_by="ticker",
        threads=True,
        auto_adjust=False,
        progress=False,
    )

    if raw.empty:
        raise ValueError("Downloaded data is empty; check ticker symbols and date range")

    if isinstance(raw.columns, pd.MultiIndex):
        if len(ticker_list) == 1:
            ticker = ticker_list[0]
            raw.columns = raw.columns.get_level_values(1)
            raw = raw.reset_index()
            raw.columns = [_normalize_column_name(str(col)) for col in raw.columns]
            raw = raw.rename(columns={"date": "date"})
        else:
            frames: list[pd.DataFrame] = []
            for ticker in ticker_list:
                try:
                    ticker_data = raw[ticker].copy()
                except KeyError:
                    continue
                ticker_data = ticker_data.reset_index()
                ticker_data.columns = [
                    _normalize_column_name(str(col)) for col in ticker_data.columns
                ]
                ticker_data["ticker"] = str(ticker).strip().upper()
                frames.append(ticker_data)
            if not frames:
                raise ValueError("Downloaded data contains no valid ticker columns")
            raw = pd.concat(frames, ignore_index=True)
    else:
        raw = raw.reset_index()
        raw.columns = [_normalize_column_name(str(col)) for col in raw.columns]

    date_col = _find_date_column(list(raw.columns))
    if date_col is None:
        raise ValueError("Downloaded data does not contain a recognizable date column")

    raw = _coerce_date_column(raw, date_col)
    if date_col != "date":
        raw = raw.drop(columns=[date_col])

    if "ticker" not in raw and len(ticker_list) == 1:
        raw["ticker"] = str(ticker_list[0]).strip().upper()
    raw = raw.sort_values("date").reset_index(drop=True)

    if output_path is not None:
        save_market_data(raw, output_path)

    return raw
