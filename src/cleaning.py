from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# -----------------------------
# Column groups (verified)
# -----------------------------
TEXT_COLS = (
    "User country",
    "Period of stay",
    "Traveler type",
    "status",
    "Hotel name",
    "User continent",
    "Review month",
    "Review weekday",
)

NUMERIC_COLS = (
    "Nr. reviews",
    "Nr. hotel reviews",
    "Helpful votes",
    "Score",
    "Hotel stars",
    "Nr. rooms",
    "Member years",
)

BINARY_YESNO_COLS = (
    "Pool",
    "Gym",
    "Tennis court",
    "Spa",
    "Casino",
    "Free internet",
)


@dataclass(frozen=True)
class CleanConfig:
    drop_fully_empty_rows: bool = True
    drop_duplicates: bool = True
    enforce_score_range: bool = True
    yes_tokens: tuple[str, ...] = ("YES", "Y", "1", "TRUE")
    no_tokens: tuple[str, ...] = ("NO", "N", "0", "FALSE")


def _strip_text_keep_na(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip()


def _to_numeric_inplace(df: pd.DataFrame, cols: tuple[str, ...]) -> None:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")


def _to_yesno_binary_inplace(df: pd.DataFrame, cols: tuple[str, ...], cfg: CleanConfig) -> None:
    yes = set(cfg.yes_tokens)
    no = set(cfg.no_tokens)

    for c in cols:
        s = _strip_text_keep_na(df[c]).str.upper()

        out = pd.Series(np.nan, index=df.index, dtype="float64")
        out[s.isin(yes)] = 1.0
        out[s.isin(no)] = 0.0

        df[c] = out.astype("Int64")


def missingness_report(df: pd.DataFrame) -> pd.Series:
    return df.isna().mean().sort_values(ascending=False).rename("missing_share")


def clean_data(df: pd.DataFrame, cfg: Optional[CleanConfig] = None) -> pd.DataFrame:
    cfg = cfg or CleanConfig()
    out = df.copy()

    # Drop fully empty rows like ';;;;;;;;;;'
    if cfg.drop_fully_empty_rows:
        out = out.dropna(how="all")

    # Strip text columns
    for c in TEXT_COLS:
        out[c] = _strip_text_keep_na(out[c])

    # Convert numeric and binary columns
    _to_numeric_inplace(out, NUMERIC_COLS)
    _to_yesno_binary_inplace(out, BINARY_YESNO_COLS, cfg)

    # Optional deduplication
    if cfg.drop_duplicates:
        out = out.drop_duplicates()

    # Sanity check score
    if cfg.enforce_score_range and out["Score"].notna().any():
        bad = out.loc[out["Score"].notna() & ~out["Score"].between(1, 5)]
        if not bad.empty:
            raise ValueError(f"Found {len(bad)} rows with Score outside [1, 5].")

    return out