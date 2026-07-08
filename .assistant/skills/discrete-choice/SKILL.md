---
name: discrete-choice
description: >
  Discrete choice modeling (multinomial logit / conditional logit) for pricing,
  assortment, offer ranking, and any customer decision problem where a person
  selects one option from a finite set of alternatives. Load when the user mentions
  discrete choice, MNL, conditional logit, price elasticity, choice modeling,
  willingness to pay, price optimization, softmax utility, random utility theory,
  IIA, alternative-specific constants, or outside option. Also load when the user
  is working with the discrete_choice_agent package.
---

# Discrete Choice Skill

## Package location

This skill is bundled with the `discrete-choice-agent` repository. After cloning
the repository into your Databricks workspace, the package lives at:

```
{REPO_ROOT}/
  src/discrete_choice_agent/
    __init__.py
    data_contract.py    # ChoiceDataSpec, validate_choice_data
    features.py         # build_design_matrices
    model.py            # ConditionalLogitModel, fit_conditional_logit
    optimize.py         # optimize_prices_for_groups
    workflow.py         # train_choice_workflow (end-to-end orchestration)
  examples/
    Discrete Choice - Synthetic Example  # runnable end-to-end notebook
  docs/
    MODELING_GUIDE.md
```

Add the package to your Python path in a notebook cell:

```python
import sys
sys.path.insert(0, "/Workspace/{path_to_cloned_repo}/src")
```

---

## Core concepts

A discrete choice model predicts which option a decision-maker selects from a finite
set of mutually exclusive alternatives. The model is grounded in random utility theory:
each alternative receives a utility score that is a function of its attributes and the
decision context. The choice probability is the softmax of the utilities over all
available alternatives in the choice set.

The conditional logit utility for occasion `i` and alternative `j` is:

```
V_ij = beta_j * price_ij + ASC_j + context_effects
P(j|i) = exp(V_ij) / sum_k exp(V_ik)
```

`beta_j` is negative (higher price lowers utility). The implied optimal markup is `-1/beta_j`.

---

## Data contract

The package expects **long-format** data: one row per `(occasion_id, alternative_id)` pair.

Required:
- `occasion_id` — unique identifier for each choice event
- `alternative_id` — identifier for the offered option
- `chosen` — 1 if selected, 0 otherwise

Optional:
- `price` — numeric price or cost (used for price sensitivity)
- `market_id` — market, region, store, route, or other grouping context
- `segment_id` — customer segment or persona
- `availability` — 0/1 flag for whether this alternative was in the choice set

One alternative should represent the outside option (e.g. `"no_purchase"`, `"none"`,
`"other"`). Exactly one row per occasion must have `chosen=1`.

Use `ChoiceDataSpec` to name columns:

```python
from discrete_choice_agent import ChoiceDataSpec

spec = ChoiceDataSpec(
    occasion_id_col="occasion_id",
    alternative_id_col="alternative_id",
    chosen_col="chosen",
    price_col="price",
    market_col="market_id",        # optional
    segment_col="segment_id",      # optional
)
```

---

## Workflow steps

### 1. Validate data

```python
from discrete_choice_agent import validate_choice_data
validate_choice_data(df, spec)
```

Checks: required columns present, exactly one chosen per occasion, at least two
alternatives per occasion, 0/1 values in chosen.

### 2. Train the model

```python
from discrete_choice_agent.workflow import train_choice_workflow

result = train_choice_workflow(df=df, spec=spec, max_iter=200)
model = result["model"]    # ConditionalLogitModel
metrics = result["metrics"]
```

The trainer uses PyTorch L-BFGS on GPU when available. Feature matrix includes
price × alternative interactions and dummy variables for market and segment.

### 3. Inspect coefficients

```python
import pandas as pd
coef_df = pd.DataFrame({
    "feature": model.feature_columns,
    "beta": model.beta,
})
asc_df = pd.DataFrame({
    "alternative": [a for a in model.alternatives if a != model.base_alternative],
    "asc": model.asc,
})
```

All price coefficients should be negative. Implied optimal markup per alternative is
`-1 / beta` for the price × alternative feature.

### 4. Optimize prices

```python
from discrete_choice_agent.optimize import optimize_prices_for_groups

baseline_prices = df[df["alternative_id"] != model.base_alternative] \
    .groupby("alternative_id")["price"].mean().to_dict()

price_bounds = df[df["alternative_id"] != model.base_alternative] \
    .groupby("alternative_id")["price"] \
    .agg(["min", "max"]) \
    .apply(lambda r: (float(r["min"]), float(r["max"])), axis=1) \
    .to_dict()

recommendations = optimize_prices_for_groups(
    model=model,
    baseline_prices=baseline_prices,
    price_bounds=price_bounds,
    occasion_volume=df["occasion_id"].nunique(),
)
```

The optimizer uses `scipy L-BFGS-B` and searches jointly across all offered alternatives
within the provided bounds.

---

## Common pitfalls

**Jensen's inequality in aggregate scoring.** Evaluating predicted revenue using
average prices overstates revenue because softmax is concave. Always score at
individual-level prices when validating model calibration.

**Choice set construction errors.** If an alternative is missing from some occasions
but not others, the training data is inconsistent. Use `availability_col` to mark
unavailable alternatives explicitly rather than omitting rows.

**IIA (Independence of Irrelevant Alternatives).** The MNL assumes the ratio of
probabilities between any two alternatives is independent of all other alternatives.
This overstates substitution toward the nearest alternative when one is removed. For
strong substitution patterns consider nested logit as an extension.

**No_purchase baseline.** Always include an outside option so the model can estimate
the extensive margin (whether to buy at all) separately from the intensive margin
(which option to buy). Its utility is fixed at zero by convention.

**Price bounds in optimization.** Always bound optimization within the observed data
range. Extrapolating beyond observed prices uses the model in a region where it was
not estimated and probability predictions are unreliable.

---

## Generating synthetic data for testing

```python
from discrete_choice_agent.synthetic import generate_synthetic_choice_data

df = generate_synthetic_choice_data(
    n_occasions=2000,
    alternatives=["plan_basic", "plan_standard", "plan_premium", "no_purchase"],
    market_ids=["region_north", "region_south", "region_west"],
    seed=42,
)
```

---

## Customer adaptation checklist

1. Map source data columns to `ChoiceDataSpec` column names.
2. Confirm one outside option alternative is present in every occasion.
3. Confirm exactly one `chosen=1` row per occasion.
4. Run `validate_choice_data` before training.
5. Check that all fitted price coefficients are negative. Positive price coefficients
   indicate a data or feature construction problem.
6. Validate at individual level: predicted revenue / actual revenue should be ~1.0.
7. Apply price bounds from observed data before running optimization.
