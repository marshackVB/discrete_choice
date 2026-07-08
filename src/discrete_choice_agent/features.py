from __future__ import annotations

import numpy as np
import pandas as pd

from .data_contract import ChoiceDataSpec



def build_design_matrices(df: pd.DataFrame, spec: ChoiceDataSpec) -> dict[str, object]:
    alternatives = sorted(df[spec.alternative_id_col].unique().tolist())
    base_alternative = "no_purchase" if "no_purchase" in alternatives else alternatives[-1]
    modeled_alternatives = [alt for alt in alternatives if alt != base_alternative]

    working = df.copy()
    for alt in modeled_alternatives:
        working[f"price_x_{alt}"] = np.where(
            working[spec.alternative_id_col] == alt,
            working[spec.price_col].astype(float),
            0.0,
        )

    feature_columns = [f"price_x_{alt}" for alt in modeled_alternatives]

    if spec.market_col:
        market_dummies = pd.get_dummies(working[spec.market_col], prefix=spec.market_col, drop_first=True)
        working = pd.concat([working, market_dummies], axis=1)
        feature_columns.extend(market_dummies.columns.tolist())

    if spec.segment_col:
        segment_dummies = pd.get_dummies(working[spec.segment_col], prefix=spec.segment_col, drop_first=True)
        working = pd.concat([working, segment_dummies], axis=1)
        feature_columns.extend(segment_dummies.columns.tolist())

    for col in spec.context_feature_cols:
        if pd.api.types.is_numeric_dtype(working[col]):
            feature_columns.append(col)

    x = working[feature_columns].astype(float).to_numpy()
    y = working[spec.chosen_col].astype(int).to_numpy()
    occasion_ids = working[spec.occasion_id_col].to_numpy()

    return {
        "frame": working,
        "x": x,
        "y": y,
        "feature_columns": feature_columns,
        "alternatives": alternatives,
        "base_alternative": base_alternative,
        "modeled_alternatives": modeled_alternatives,
        "occasion_ids": occasion_ids,
    }
