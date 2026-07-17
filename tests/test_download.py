from pathlib import Path

import pandas as pd
import pytest

from src.data.download import normalize_columns, save_data, validate_ohlc_data


def create_valid_raw_data() -> pd.DataFrame:
    """Create a small valid Yahoo-style dataset."""
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ]
            ),
            "Open": [2600.0, 2610.0, 2620.0],
            "High": [2620.0, 2630.0, 2640.0],
            "Low": [2590.0, 2600.0, 2610.0],
            "Close": [2610.0, 2620.0, 2630.0],
            "Adj Close": [2610.0, 2620.0, 2630.0],
            "Volume": [1000, 1200, 1100],
        }
    )


def test_normalize_columns() -> None:
    """Normalization should produce standard lowercase columns."""
    raw_data = create_valid_raw_data()

    normalized = normalize_columns(raw_data)

    assert list(normalized.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    assert normalized["timestamp"].dt.tz is not None
    assert len(normalized) == 3


def test_validate_ohlc_data_accepts_valid_data() -> None:
    """Valid OHLC data should pass validation."""
    normalized = normalize_columns(create_valid_raw_data())

    validate_ohlc_data(normalized)


def test_validate_ohlc_data_rejects_invalid_high() -> None:
    """A high below the close should fail validation."""
    normalized = normalize_columns(create_valid_raw_data())
    normalized.loc[0, "high"] = 2500.0

    with pytest.raises(ValueError, match="invalid high"):
        validate_ohlc_data(normalized)


def test_validate_ohlc_data_rejects_duplicate_timestamps() -> None:
    """Duplicate timestamps should fail validation."""
    normalized = normalize_columns(create_valid_raw_data())
    normalized.loc[1, "timestamp"] = normalized.loc[0, "timestamp"]

    with pytest.raises(ValueError, match="duplicate timestamps"):
        validate_ohlc_data(normalized)


def test_save_data_creates_csv(tmp_path: Path) -> None:
    """The save function should create a readable CSV."""
    normalized = normalize_columns(create_valid_raw_data())
    output_path = tmp_path / "gold.csv"

    save_data(normalized, output_path)

    assert output_path.exists()

    saved_data = pd.read_csv(output_path)

    assert len(saved_data) == 3
    assert list(saved_data.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]