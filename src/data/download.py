from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class DownloadConfig:
    """Configuration for downloading historical OHLC data."""

    symbol: str = "GC=F"
    start_date: str = "2015-01-01"
    end_date: str | None = None
    interval: str = "1d"
    output_path: Path = Path("data/raw/gold_ohlc_daily.csv")


def download_ohlc_data(config: DownloadConfig) -> pd.DataFrame:
    """
    Download historical Gold OHLC data from Yahoo Finance.

    The GC=F symbol represents COMEX Gold Futures and is being used as
    a publicly available proxy for XAUUSD spot Gold data.
    """
    end_date = config.end_date or date.today().isoformat()

    data = yf.download(
        tickers=config.symbol,
        start=config.start_date,
        end=end_date,
        interval=config.interval,
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
        multi_level_index=False,
    )

    if data.empty:
        raise ValueError(
            f"No data was returned for symbol {config.symbol}. "
            "Check the symbol, dates, interval, or network connection."
        )

    data = normalize_columns(data)
    validate_ohlc_data(data)

    return data


def normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Convert downloaded data into a predictable tabular format."""
    normalized = data.copy()

    normalized = normalized.reset_index()

    normalized.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in normalized.columns
    ]

    if "date" in normalized.columns:
        normalized = normalized.rename(columns={"date": "timestamp"})

    if "datetime" in normalized.columns:
        normalized = normalized.rename(columns={"datetime": "timestamp"})

    if "adj_close" in normalized.columns:
        normalized = normalized.drop(columns=["adj_close"])

    available_columns = [
        column for column in REQUIRED_COLUMNS if column in normalized.columns
    ]

    normalized = normalized[available_columns]

    normalized["timestamp"] = pd.to_datetime(
        normalized["timestamp"],
        utc=True,
    )

    numeric_columns = ["open", "high", "low", "close", "volume"]

    for column in numeric_columns:
        normalized[column] = pd.to_numeric(
            normalized[column],
            errors="coerce",
        )

    normalized = normalized.sort_values("timestamp")
    normalized = normalized.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )
    normalized = normalized.reset_index(drop=True)

    return normalized


def validate_ohlc_data(data: pd.DataFrame) -> None:
    """Validate the structure and basic integrity of OHLC data."""
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing_columns:
        raise ValueError(
            "Downloaded data is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("The normalized dataset is empty.")

    if data["timestamp"].isna().any():
        raise ValueError("Dataset contains invalid timestamps.")

    price_columns = ["open", "high", "low", "close"]

    if data[price_columns].isna().any().any():
        raise ValueError("Dataset contains missing OHLC prices.")

    if (data[price_columns] <= 0).any().any():
        raise ValueError("OHLC prices must be greater than zero.")

    invalid_high = data["high"] < data[["open", "close", "low"]].max(axis=1)

    if invalid_high.any():
        raise ValueError("Some rows contain an invalid high price.")

    invalid_low = data["low"] > data[["open", "close", "high"]].min(axis=1)

    if invalid_low.any():
        raise ValueError("Some rows contain an invalid low price.")

    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError("Dataset timestamps are not sorted chronologically.")

    if data["timestamp"].duplicated().any():
        raise ValueError("Dataset contains duplicate timestamps.")


def save_data(data: pd.DataFrame, output_path: Path) -> None:
    """Save normalized OHLC data to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%dT%H:%M:%SZ",
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download historical Gold OHLC data."
    )

    parser.add_argument(
        "--symbol",
        default="GC=F",
        help="Yahoo Finance symbol. Default: GC=F",
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        help="Download start date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Exclusive end date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        help="Candle interval. Default: 1d",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/gold_ohlc_daily.csv"),
        help="Location of the output CSV file.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the data download pipeline."""
    args = parse_arguments()

    config = DownloadConfig(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        interval=args.interval,
        output_path=args.output,
    )

    data = download_ohlc_data(config)
    save_data(data, config.output_path)

    print("Gold OHLC data downloaded successfully.")
    print(f"Symbol: {config.symbol}")
    print(f"Rows: {len(data):,}")
    print(f"Start: {data['timestamp'].min()}")
    print(f"End: {data['timestamp'].max()}")
    print(f"Saved to: {config.output_path}")


if __name__ == "__main__":
    main()