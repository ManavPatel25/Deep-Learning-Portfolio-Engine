import pandas as pd
import pytest

from deep_learning_portfolio_engine.data.loader import (
    download_corporate_actions,
    download_market_data,
    load_market_data,
    preprocess_market_data,
    save_market_data,
    validate_temporal_split,
)


def test_load_csv_mixed_case_columns(tmp_path):
    csv_path = tmp_path / "mixed_case.csv"
    csv_path.write_text("Date,Value,OtherValue\n2024-01-01,1,10\n2024-01-02,2,20\n")

    df = load_market_data(csv_path)

    assert list(df.columns) == ["date", "value", "other_value"]
    assert len(df) == 2


def test_load_csv_date_parsing_utc_naive(tmp_path):
    csv_path = tmp_path / "dates.csv"
    csv_path.write_text("date,value\n2024-01-01 12:00:00+00:00,1\n2024-01-02 08:30:00+00:00,2\n")

    df = load_market_data(csv_path)

    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df["date"].dt.tz is None
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-01 12:00:00")


def test_load_csv_chronological_sorting(tmp_path):
    csv_path = tmp_path / "unsorted.csv"
    csv_path.write_text("date,value\n2024-03-01,3\n2024-01-01,1\n2024-02-01,2\n")

    df = load_market_data(csv_path)

    assert df["date"].is_monotonic_increasing
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-01")
    assert df["date"].iloc[-1] == pd.Timestamp("2024-03-01")


def test_load_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        load_market_data(missing_path)


def test_load_unsupported_extension(tmp_path):
    file_path = tmp_path / "data.txt"
    file_path.write_text("date,value\n2024-01-01,1\n")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_market_data(file_path)


def test_load_missing_date_column(tmp_path):
    csv_path = tmp_path / "no_date.csv"
    csv_path.write_text("value,other\n1,10\n2,20\n")

    with pytest.raises(ValueError, match="date"):
        load_market_data(csv_path)


def test_load_invalid_dates(tmp_path):
    csv_path = tmp_path / "invalid_dates.csv"
    csv_path.write_text("date,value\nnot-a-date,1\n2024-01-02,2\n")

    with pytest.raises(ValueError, match="date"):
        load_market_data(csv_path)


def test_load_empty_data(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("date,value\n")

    with pytest.raises(ValueError):
        load_market_data(csv_path)


def test_save_load_round_trip(tmp_path):
    original_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-01"]),
            "value": [2, 1],
            "other_value": [20, 10],
        }
    )
    save_path = tmp_path / "round_trip.csv"

    save_market_data(original_df, save_path)
    loaded_df = load_market_data(save_path)

    pd.testing.assert_frame_equal(
        loaded_df,
        original_df.sort_values("date").reset_index(drop=True),
    )


def test_preprocess_column_normalization_and_utc_naive():
    df = pd.DataFrame(
        {
            "Date": ["2024-01-01 12:00:00+00:00", "2024-01-02 08:30:00+00:00"],
            "Open": [10.0, 11.0],
            "High": [12.0, 13.0],
            "Low": [9.0, 10.0],
            "Close": [11.0, 12.0],
            "Volume": [100, 200],
        }
    )

    result, audit = preprocess_market_data(df)

    assert list(result.columns) == [
        "date", "open", "high", "low", "close", "volume", "return",
        "outlier_flag", "anomaly_flag", "frequency_gap_flag", "stale_price_flag",
        "data_quality_score",
    ]
    assert pd.api.types.is_datetime64_any_dtype(result["date"])
    assert result["date"].dt.tz is None
    assert result["date"].iloc[0] == pd.Timestamp("2024-01-01 12:00:00")


def test_preprocess_duplicate_removal_most_complete_row():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "open": [10.0, 10.0, 11.0],
            "high": [12.0, None, 13.0],
            "low": [9.0, 9.0, 10.0],
            "close": [11.0, 11.0, 12.0],
            "volume": [100, 100, 200],
        }
    )

    result, audit = preprocess_market_data(df)

    assert len(result) == 2
    assert result.loc[result["date"] == "2024-01-01", "high"].iloc[0] == 12.0


def test_preprocess_chronological_sorting_before_forward_fill():
    df = pd.DataFrame(
        {
            "date": ["2024-03-01", "2024-01-01", "2024-02-01"],
            "open": [13.0, 10.0, None],
            "high": [14.0, 12.0, 13.0],
            "low": [12.0, 9.0, 10.0],
            "close": [13.5, 11.0, 12.0],
            "volume": [300, 100, 200],
        }
    )

    result, audit = preprocess_market_data(df)

    assert result["date"].is_monotonic_increasing
    assert result.loc[result["date"] == "2024-02-01", "open"].iloc[0] == 10.0


def test_preprocess_invalid_ohlc_and_negative_volume_removal():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "open": [10.0, -1.0, 11.0, 12.0],
            "high": [12.0, 13.0, 9.0, 14.0],
            "low": [9.0, 10.0, 10.0, 15.0],
            "close": [11.0, 12.0, 12.0, 13.0],
            "volume": [100, 200, -50, 300],
        }
    )

    result, audit = preprocess_market_data(df)

    assert len(result) == 1
    assert result["date"].iloc[0] == pd.Timestamp("2024-01-01")


def test_preprocess_outlier_flag_and_anomaly_flag_columns():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "open": [10.0, 100.0, 11.0],
            "high": [12.0, 101.0, 13.0],
            "low": [9.0, 99.0, 10.0],
            "close": [11.0, 100.0, 12.0],
            "volume": [100, 1000, 200],
        }
    )

    result, audit = preprocess_market_data(df, outlier_zscore=1.0)

    assert "outlier_flag" in result.columns
    assert "anomaly_flag" in result.columns
    assert result["outlier_flag"].sum() > 0
    assert result["anomaly_flag"].sum() > 0


def test_preprocess_invalid_fill_method_error():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "open": [10.0, None],
            "high": [12.0, 13.0],
            "low": [9.0, 10.0],
            "close": [11.0, 12.0],
            "volume": [100, 200],
        }
    )

    with pytest.raises(ValueError, match="fill_method"):
        preprocess_market_data(df, fill_method="invalid_method")


def test_preprocess_invalid_outlier_zscore_error():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "open": [10.0, 11.0],
            "high": [12.0, 13.0],
            "low": [9.0, 10.0],
            "close": [11.0, 12.0],
            "volume": [100, 200],
        }
    )

    with pytest.raises(ValueError, match="outlier_zscore"):
        preprocess_market_data(df, outlier_zscore=0)


def test_preprocess_audit_counts():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"],
            "open": [10.0, 10.0, None, -1.0],
            "high": [12.0, None, 13.0, 14.0],
            "low": [9.0, 9.0, 10.0, 15.0],
            "close": [11.0, 11.0, 12.0, 13.0],
            "volume": [100, 100, 200, -50],
        }
    )

    result, audit = preprocess_market_data(df)

    assert audit["duplicates_removed"] == 1
    assert audit["invalid_rows_removed"] == 1
    assert audit["missing_values_filled"] == 1


def test_download_corporate_actions(monkeypatch):
    history = pd.DataFrame(
        {
            "Dividends": [0.0, 0.25],
            "Stock Splits": [0.0, 2.0],
        },
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kwargs):
            return history

    monkeypatch.setattr("deep_learning_portfolio_engine.data.loader.yf.Ticker", FakeTicker)
    result = download_corporate_actions("aapl", "2024-01-01", "2024-01-03")

    assert list(result.columns) == ["date", "ticker", "dividends", "stock_splits"]
    assert result["ticker"].eq("AAPL").all()
    assert result["dividends"].sum() == 0.25
    assert result["stock_splits"].sum() == 2.0


def test_download_market_data_defaults_to_latest_and_labels_single_ticker(monkeypatch):
    observed = {}

    def fake_download(**kwargs):
        observed.update(kwargs)
        prices = pd.DataFrame(
            {
                "Open": [10.0, 11.0],
                "High": [11.0, 12.0],
                "Low": [9.0, 10.0],
                "Close": [10.5, 11.5],
                "Volume": [100, 120],
            },
            index=pd.DatetimeIndex(
                pd.to_datetime(["2026-11-19", "2026-11-20"]),
                name="Date",
            ),
        )
        return prices

    monkeypatch.setattr("deep_learning_portfolio_engine.data.loader.yf.download", fake_download)

    result = download_market_data("aapl", start="2026-01-01")

    assert observed["end"] is None
    assert result["ticker"].eq("AAPL").all()
    assert result["date"].max() == pd.Timestamp("2026-11-20")


def test_validate_temporal_split_accepts_ordered_data():
    train = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"]})
    test = pd.DataFrame({"date": ["2024-01-03", "2024-01-04"]})

    validate_temporal_split(train, test)


def test_validate_temporal_split_rejects_overlap():
    train = pd.DataFrame({"date": ["2024-01-01", "2024-01-03"]})
    test = pd.DataFrame({"date": ["2024-01-03", "2024-01-04"]})

    with pytest.raises(ValueError, match="end before"):
        validate_temporal_split(train, test)


def test_preprocess_exchange_calendar_removes_holidays():
    df = pd.DataFrame(
        {
            "date": ["2024-07-03", "2024-07-04", "2024-07-05"],
            "open": [10.0, 10.0, 10.0],
            "high": [11.0, 11.0, 11.0],
            "low": [9.0, 9.0, 9.0],
            "close": [10.0, 10.0, 10.0],
            "volume": [100, 100, 100],
        }
    )

    result, audit = preprocess_market_data(
        df,
        exchange_calendar="XNYS",
        remove_non_trading_days=True,
    )

    assert result["date"].dt.date.tolist() == [pd.Timestamp("2024-07-03").date(), pd.Timestamp("2024-07-05").date()]
    assert audit["non_trading_days_flagged"] == 1
    assert audit["non_trading_rows_removed"] == 1
