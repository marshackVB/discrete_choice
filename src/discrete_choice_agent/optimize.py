from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model import ConditionalLogitModel



def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()



def optimize_prices_for_groups(
    model: ConditionalLogitModel,
    baseline_prices: dict[str, float],
    price_bounds: dict[str, tuple[float, float]],
    occasion_volume: float,
    price_feature_prefix: str = "price_x_",
) -> pd.DataFrame:
    modeled_alternatives = [alt for alt in model.alternatives if alt != model.base_alternative]
    asc_lookup = {alt: model.asc[idx] for idx, alt in enumerate(modeled_alternatives)}
    beta_lookup = {
        feature: value for feature, value in zip(model.feature_columns, model.beta.tolist())
    }

    offered = [alt for alt in modeled_alternatives if alt in baseline_prices and alt in price_bounds]

    def revenue_for_prices(price_vector: np.ndarray) -> float:
        utilities = []
        for alt_idx, alt in enumerate(offered):
            utility = asc_lookup.get(alt, 0.0)
            price_feature = f"{price_feature_prefix}{alt}"
            utility += beta_lookup.get(price_feature, 0.0) * price_vector[alt_idx]
            utilities.append(utility)
        if model.base_alternative in model.alternatives:
            utilities.append(0.0)
        probabilities = _softmax(np.array(utilities))
        seat_probs = probabilities[: len(offered)]
        return float(np.sum(price_vector * seat_probs) * occasion_volume)

    x0 = np.array([baseline_prices[alt] for alt in offered], dtype=float)
    bounds = [price_bounds[alt] for alt in offered]
    result = minimize(lambda x: -revenue_for_prices(x), x0=x0, bounds=bounds, method="L-BFGS-B")

    optimal_prices = result.x
    rows = []
    for idx, alt in enumerate(offered):
        rows.append(
            {
                "alternative_id": alt,
                "baseline_price": baseline_prices[alt],
                "optimal_price": float(optimal_prices[idx]),
                "price_change": float(optimal_prices[idx] - baseline_prices[alt]),
            }
        )
    return pd.DataFrame(rows)
