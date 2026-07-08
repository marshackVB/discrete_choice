from __future__ import annotations

import pandas as pd

from .data_contract import ChoiceDataSpec, validate_choice_data
from .features import build_design_matrices
from .model import fit_conditional_logit



def train_choice_workflow(
    df: pd.DataFrame,
    spec: ChoiceDataSpec,
    max_iter: int = 200,
    device: str | None = None,
) -> dict[str, object]:
    validate_choice_data(df, spec)
    matrices = build_design_matrices(df, spec)
    model, metrics = fit_conditional_logit(
        x=matrices["x"],
        y=matrices["y"],
        alternatives=matrices["alternatives"],
        base_alternative=matrices["base_alternative"],
        feature_columns=matrices["feature_columns"],
        max_iter=max_iter,
        device=device,
    )
    return {
        "model": model,
        "metrics": metrics,
        "design": matrices,
    }
