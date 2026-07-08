from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_choice_data(
    n_occasions: int = 1000,
    alternatives: list[str] | None = None,
    market_ids: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic long-format choice data for testing the training workflow."""
    rng = np.random.default_rng(seed)
    alternatives = alternatives or ["option_a", "option_b", "option_c", "no_purchase"]
    market_ids = market_ids or ["market_1", "market_2", "market_3"]

    non_null_alts = [alt for alt in alternatives if alt != "no_purchase"]
    price_coefficients = {alt: -rng.uniform(0.02, 0.12) for alt in non_null_alts}
    intercepts = {alt: rng.normal(loc=0.0, scale=0.8) for alt in non_null_alts}
    market_effects = {market: rng.normal(loc=0.0, scale=0.5) for market in market_ids}

    rows = []
    for occasion_idx in range(n_occasions):
        occasion_id = f"occasion_{occasion_idx}"
        market_id = rng.choice(market_ids)
        utilities = []

        for alt in alternatives:
            if alt == "no_purchase":
                price = 0.0
                utility = 0.0
            else:
                price = float(rng.uniform(5.0, 100.0))
                utility = intercepts[alt] + market_effects[market_id] + price_coefficients[alt] * price
            utilities.append(utility)
            rows.append(
                {
                    "occasion_id": occasion_id,
                    "alternative_id": alt,
                    "market_id": market_id,
                    "price": price,
                }
            )

        probs = np.exp(utilities) / np.exp(utilities).sum()
        chosen_alt = rng.choice(alternatives, p=probs)
        for offset, alt in enumerate(alternatives):
            rows[-len(alternatives) + offset]["chosen"] = int(alt == chosen_alt)

    return pd.DataFrame(rows)
