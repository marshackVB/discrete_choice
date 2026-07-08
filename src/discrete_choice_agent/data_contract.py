from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


@dataclass
class ChoiceDataSpec:
    occasion_id_col: str = "occasion_id"
    alternative_id_col: str = "alternative_id"
    chosen_col: str = "chosen"
    price_col: str = "price"
    market_col: str | None = None
    segment_col: str | None = None
    availability_col: str | None = None
    context_feature_cols: list[str] = field(default_factory=list)

    @property
    def required_columns(self) -> list[str]:
        cols = [self.occasion_id_col, self.alternative_id_col, self.chosen_col]
        if self.price_col:
            cols.append(self.price_col)
        optional = [self.market_col, self.segment_col, self.availability_col]
        cols.extend([c for c in optional if c])
        cols.extend(self.context_feature_cols)
        return cols


def _missing_columns(df: pd.DataFrame, required: Iterable[str]) -> list[str]:
    return [col for col in required if col not in df.columns]


def validate_choice_data(df: pd.DataFrame, spec: ChoiceDataSpec) -> None:
    missing = _missing_columns(df, spec.required_columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    chosen_values = set(df[spec.chosen_col].dropna().unique().tolist())
    if not chosen_values.issubset({0, 1}):
        raise ValueError(f"`{spec.chosen_col}` must contain only 0/1 values. Found: {sorted(chosen_values)}")

    chosen_per_occasion = df.groupby(spec.occasion_id_col)[spec.chosen_col].sum()
    invalid_occasions = chosen_per_occasion[chosen_per_occasion != 1]
    if not invalid_occasions.empty:
        sample = invalid_occasions.head(10).to_dict()
        raise ValueError(
            "Each occasion must have exactly one chosen alternative. "
            f"Invalid occasion counts sample: {sample}"
        )

    alt_count = df.groupby(spec.occasion_id_col)[spec.alternative_id_col].nunique()
    if (alt_count < 2).any():
        raise ValueError("Each occasion must contain at least two alternatives.")

    if spec.availability_col and not set(df[spec.availability_col].dropna().unique().tolist()).issubset({0, 1}):
        raise ValueError(f"`{spec.availability_col}` must contain only 0/1 values when provided.")
