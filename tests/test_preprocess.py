from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocess import (
    calculate_dataset_summary,
    clean_ohlc_data,
    create_direction_target,
    load_raw_data,
    save_processed_data,
)


def create_sample_ohlc_data() -> pd.DataFrame:
    """Create sample OHLC data for preprocessing tests."""
    timestamps = pd.date_range(
        start="2025-01-01",
        periods=120,
        freq="D",
        tz="UTC",
    )

    close_prices = [2600.0 + index for index in range(120)]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close_prices,
            "high": [price + 10 for price in close_prices],
            "low": [price - 10 for price in close_prices],
            "close": [price + 5 for price in close_prices],
            "volume": [1000 for _ in range(120)],
        }
    )


def test_load_raw_data_rejects_missing_file(
    tmp_path: Path,
) -> None:
    """A missing CSV should raise a useful error."""
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_raw_data(missing_path)


def test_clean_ohlc_data_sorts_timestamps() -> None:
    """Cleaning should sort the dataset chronologically."""
    sample = create_sample_ohlc_data()

    sample = sample.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    cleaned = clean_ohlc_data(sample)

    assert cleaned["timestamp"].is_monotonic_increasing


def test_clean_ohlc_data_removes_duplicate_timestamps() -> None:
    """Cleaning should remove duplicate candles."""
    sample = create_sample_ohlc_data()

    duplicate_row = sample.iloc[[0]]
    sample = pd.concat(
        [sample, duplicate_row],
        ignore_index=True,
    )

    cleaned = clean_ohlc_data(sample)

    assert len(cleaned) == 120
    assert not cleaned["timestamp"].duplicated().any()


def test_create_direction_target() -> None:
    """Target should represent the next candle direction."""
    sample = create_sample_ohlc_data()

    processed = create_direction_target(sample)

    assert len(processed) == len(sample) - 1
    assert "target" in processed.columns
    assert processed["target"].eq(1).all()


def test_create_direction_target_handles_down_move() -> None:
    """A lower next close should produce target zero."""
    sample = create_sample_ohlc_data()

    sample.loc[1, "close"] = sample.loc[0, "close"] - 20

    processed = create_direction_target(sample)

    assert processed.loc[0, "target"] == 0


def test_dataset_summary() -> None:
    """Summary should report the target distribution."""
    sample = create_sample_ohlc_data()
    processed = create_direction_target(sample)

    summary = calculate_dataset_summary(processed)

    assert summary["rows"] == 119
    assert summary["up_candles"] == 119
    assert summary["down_or_equal_candles"] == 0


def test_save_processed_data(tmp_path: Path) -> None:
    """Processed data should be saved as a CSV."""
    sample = create_sample_ohlc_data()
    processed = create_direction_target(sample)

    output_path = tmp_path / "processed.csv"

    save_processed_data(
        processed,
        output_path,
    )

    assert output_path.exists()

    saved_data = pd.read_csv(output_path)

    assert len(saved_data) == 119
    assert "target" in saved_data.columns