from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for preparing the machine-learning dataset."""

    input_path: Path = Path("data/raw/gold_ohlc_daily.csv")
    output_path: Path = Path("data/processed/gold_processed.csv")


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Load raw OHLC data from a CSV file."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file was not found: {input_path}. "
            "Run the data download command first."
        )

    data = pd.read_csv(input_path)

    if data.empty:
        raise ValueError("The raw dataset is empty.")

    return data


def clean_ohlc_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate raw OHLC market data."""
    cleaned = data.copy()

    missing_columns = set(REQUIRED_COLUMNS) - set(cleaned.columns)

    if missing_columns:
        raise ValueError(
            "Raw dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"],
        utc=True,
        errors="coerce",
    )

    numeric_columns = ["open", "high", "low", "close", "volume"]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce",
        )

    cleaned = cleaned.dropna(
        subset=["timestamp", "open", "high", "low", "close"]
    )

    cleaned = cleaned[
        (cleaned["open"] > 0)
        & (cleaned["high"] > 0)
        & (cleaned["low"] > 0)
        & (cleaned["close"] > 0)
    ]

    valid_high = (
        cleaned["high"]
        >= cleaned[["open", "low", "close"]].max(axis=1)
    )

    valid_low = (
        cleaned["low"]
        <= cleaned[["open", "high", "close"]].min(axis=1)
    )

    cleaned = cleaned[valid_high & valid_low]

    cleaned = cleaned.sort_values("timestamp")

    cleaned = cleaned.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )

    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid rows remain after cleaning.")

    if len(cleaned) < 100:
        raise ValueError(
            "The dataset contains fewer than 100 valid candles. "
            "More historical data is required."
        )

    return cleaned


def create_direction_target(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create the binary next-candle direction target.

    Target:
        1: next close is greater than the current close.
        0: next close is less than or equal to the current close.
    """
    prepared = data.copy()

    prepared["next_close"] = prepared["close"].shift(-1)

    prepared["target"] = (
        prepared["next_close"] > prepared["close"]
    ).astype("int8")

    prepared = prepared.dropna(subset=["next_close"])

    prepared = prepared.drop(columns=["next_close"])

    prepared = prepared.reset_index(drop=True)

    return prepared


def calculate_dataset_summary(data: pd.DataFrame) -> dict[str, object]:
    """Calculate basic information about the processed dataset."""
    class_counts = data["target"].value_counts().sort_index()
    class_distribution = (
        data["target"]
        .value_counts(normalize=True)
        .sort_index()
    )

    return {
        "rows": len(data),
        "start_timestamp": str(data["timestamp"].min()),
        "end_timestamp": str(data["timestamp"].max()),
        "up_candles": int(class_counts.get(1, 0)),
        "down_or_equal_candles": int(class_counts.get(0, 0)),
        "up_percentage": round(
            float(class_distribution.get(1, 0.0) * 100),
            2,
        ),
        "down_or_equal_percentage": round(
            float(class_distribution.get(0, 0.0) * 100),
            2,
        ),
    }


def save_processed_data(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save the processed dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%dT%H:%M:%SZ",
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare Gold OHLC data for feature engineering."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/gold_ohlc_daily.csv"),
        help="Path to the raw OHLC CSV.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/gold_processed.csv"),
        help="Path for the processed CSV.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the data preprocessing pipeline."""
    args = parse_arguments()

    config = PreprocessConfig(
        input_path=args.input,
        output_path=args.output,
    )

    raw_data = load_raw_data(config.input_path)
    cleaned_data = clean_ohlc_data(raw_data)
    processed_data = create_direction_target(cleaned_data)

    save_processed_data(
        processed_data,
        config.output_path,
    )

    summary = calculate_dataset_summary(processed_data)

    print("Data preprocessing completed successfully.")
    print(f"Rows: {summary['rows']:,}")
    print(f"Start: {summary['start_timestamp']}")
    print(f"End: {summary['end_timestamp']}")
    print(
        "Up candles: "
        f"{summary['up_candles']} "
        f"({summary['up_percentage']}%)"
    )
    print(
        "Down or equal candles: "
        f"{summary['down_or_equal_candles']} "
        f"({summary['down_or_equal_percentage']}%)"
    )
    print(f"Saved to: {config.output_path}")


if __name__ == "__main__":
    main()