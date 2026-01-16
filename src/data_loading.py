from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


# Paths (portable / GitHub-safe)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "LasVegasTripAdvisorReviews-Dataset.csv"

# Load configuration
@dataclass(frozen=True)
class LoadConfig:
    path: Path = DEFAULT_DATA_PATH
    sep: str = ";"  # CRITICAL: your dataset is semicolon-separated
    encoding: str = "utf-8"
    na_values: tuple[str, ...] = ("", "NA", "N/A", "null", "None")
    keep_default_na: bool = True


# Required columns (from your header)
REQUIRED_COLUMNS: tuple[str, ...] = (
    "User country",
    "Nr. reviews",
    "Nr. hotel reviews",
    "Helpful votes",
    "Score",
    "Period of stay",
    "Traveler type",
    "Pool",
    "Gym",
    "Tennis court",
    "Spa",
    "status",
    "Casino",
    "Free internet",
    "Hotel name",
    "Hotel stars",
    "Nr. rooms",
    "User continent",
    "Member years",
    "Review month",
    "Review weekday",
)


def _drop_unnamed_or_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops columns created by malformed headers like 'Hotel name;;Hotel stars'
    (empty column name) and pandas-generated 'Unnamed: x' columns.
    """
    keep_cols: list[str] = []
    for c in df.columns:
        name = str(c).strip()
        if name == "" or name.lower().startswith("unnamed:"):
            continue
        keep_cols.append(name)
    return df.loc[:, keep_cols].copy()


def _assert_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns.\n"
            f"Missing: {missing}\n"
            f"Available: {list(df.columns)}\n\n"
            "Most common cause: wrong delimiter. This dataset requires sep=';'."
        )


def load_data(config: Optional[LoadConfig] = None) -> pd.DataFrame:
    """Load the dataset with strict validation."""
    config = config or LoadConfig()
    path = Path(config.path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(
        path,
        sep=config.sep,
        encoding=config.encoding,
        na_values=config.na_values,
        keep_default_na=config.keep_default_na,
    )

    if df.empty:
        raise ValueError("Loaded dataset is empty. Check the CSV and delimiter.")

    df.columns = [str(c).strip() for c in df.columns]
    df = _drop_unnamed_or_empty_columns(df)

    _assert_required_columns(df, REQUIRED_COLUMNS)
    return df


def load_data_quick(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Convenience wrapper for notebooks."""
    return load_data(LoadConfig(path=Path(path)))