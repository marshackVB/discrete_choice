# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Overview
# MAGIC %md
# MAGIC ## Discrete Choice Agent — Synthetic Data Example
# MAGIC
# MAGIC This notebook walks through the full `discrete_choice_agent` workflow using synthetically generated data. It is designed to let any customer verify the package is working correctly and understand the end-to-end pipeline before connecting their own data.
# MAGIC
# MAGIC **Steps:**
# MAGIC 1. Install the package
# MAGIC 2. Generate synthetic choice data
# MAGIC 3. Validate the data contract
# MAGIC 4. Train the conditional logit model
# MAGIC 5. Inspect estimated coefficients
# MAGIC 6. Optimize prices
# MAGIC 7. Scatterplot of predicted choice probability vs. average price
# MAGIC 8. Actual vs. individual-level predicted revenue
# MAGIC 9. Heatmap of optimal price changes by market and alternative
# MAGIC 10. Revenue lift from optimal pricing by market

# COMMAND ----------

# DBTITLE 1,Install dependencies
# MAGIC %pip install torch scipy --quiet
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,Install package
import sys

# Update this path to match where you cloned the repository in your workspace.
# Example: "/Workspace/Users/your.name@your-company.com/discrete_choice"
REPO_ROOT = "/Workspace/Users/{your-username}/{path-to-repo}"

sys.path.insert(0, f"{REPO_ROOT}/src")
print(f"Added to path: {REPO_ROOT}/src")

# COMMAND ----------

# DBTITLE 1,Step 1 intro
# MAGIC %md
# MAGIC ##### Step 1: Generate synthetic choice data
# MAGIC
# MAGIC `generate_synthetic_choice_data` creates a long-format DataFrame with one row per `(occasion_id, alternative_id)` pair. Each occasion represents one customer decision event. The data generator uses known true price coefficients so the model can be verified against ground truth.

# COMMAND ----------

# DBTITLE 1,Generate synthetic data
from discrete_choice_agent.synthetic import generate_synthetic_choice_data

df = generate_synthetic_choice_data(
    n_occasions=2000,
    alternatives=["option_a", "option_b", "option_c", "no_purchase"],
    market_ids=["market_1", "market_2", "market_3"],
    seed=42,
)

print(f"Rows: {len(df):,}  |  Occasions: {df['occasion_id'].nunique():,}  |  Alternatives: {df['alternative_id'].nunique()}")
df.head(8)

# COMMAND ----------

# DBTITLE 1,Step 2 intro
# MAGIC %md
# MAGIC ##### Step 2: Define the data contract
# MAGIC
# MAGIC `ChoiceDataSpec` names the columns in your DataFrame. Swap in your own column names when connecting real data.

# COMMAND ----------

# DBTITLE 1,Define data contract
from discrete_choice_agent.data_contract import ChoiceDataSpec, validate_choice_data

spec = ChoiceDataSpec(
    occasion_id_col="occasion_id",
    alternative_id_col="alternative_id",
    chosen_col="chosen",
    price_col="price",
    market_col="market_id",
)

validate_choice_data(df, spec)
print("Data contract validation passed.")

# COMMAND ----------

# DBTITLE 1,Step 3 intro
# MAGIC %md
# MAGIC ##### Step 3: Train the conditional logit model
# MAGIC
# MAGIC The trainer builds a price × alternative feature matrix, adds market dummy variables, and fits a conditional logit using PyTorch L-BFGS. GPU is used automatically when available.

# COMMAND ----------

# DBTITLE 1,Train model
from discrete_choice_agent.workflow import train_choice_workflow
import pandas as pd

artifacts = train_choice_workflow(df=df, spec=spec, max_iter=200)
model = artifacts["model"]

print("Training complete.")
print(pd.Series(artifacts["metrics"]))

# COMMAND ----------

# DBTITLE 1,Step 4 intro
# MAGIC %md
# MAGIC ##### Step 4: Inspect estimated coefficients
# MAGIC
# MAGIC All price coefficients (`price_x_*`) should be negative — higher price reduces the probability of choosing an alternative. The implied optimal markup for each alternative is `-1 / beta`.

# COMMAND ----------

# DBTITLE 1,Inspect coefficients
import pandas as pd
import numpy as np

coef_df = pd.DataFrame({
    "feature": model.feature_columns,
    "beta": model.beta,
})
coef_df["implied_markup"] = np.where(
    coef_df["feature"].str.startswith("price_x_"),
    -1.0 / coef_df["beta"],
    float("nan"),
)
print("Beta coefficients:")
display(coef_df)

asc_df = pd.DataFrame({
    "alternative": [a for a in model.alternatives if a != model.base_alternative],
    "asc": model.asc,
})
print("\nAlternative-specific constants (relative to base):")
display(asc_df)

# COMMAND ----------

# DBTITLE 1,Step 5 intro
# MAGIC %md
# MAGIC ##### Step 5: Optimize prices
# MAGIC
# MAGIC For each offered alternative, find the price that maximises expected revenue, bounded by the observed min and max prices in the training data. The optimizer searches jointly across all alternatives because changing one price shifts demand to the others through the shared softmax denominator.

# COMMAND ----------

# DBTITLE 1,Optimize prices
from discrete_choice_agent.optimize import optimize_prices_for_groups

baseline_prices = (
    df[df["alternative_id"] != model.base_alternative]
    .groupby("alternative_id")["price"]
    .mean()
    .to_dict()
)

price_bounds = (
    df[df["alternative_id"] != model.base_alternative]
    .groupby("alternative_id")["price"]
    .agg(["min", "max"])
    .apply(lambda row: (float(row["min"]), float(row["max"])), axis=1)
    .to_dict()
)

recommendations = optimize_prices_for_groups(
    model=model,
    baseline_prices=baseline_prices,
    price_bounds=price_bounds,
    occasion_volume=df["occasion_id"].nunique(),
)

print("Recommended price changes:")
display(recommendations.sort_values("alternative_id").reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Step 6 intro
# MAGIC %md
# MAGIC ##### Step 7: Scatterplot of predicted choice probability vs. average price
# MAGIC
# MAGIC Each point represents one `(market, alternative)` combination scored at that market's average observed price. A downward-sloping relationship confirms that the model has correctly learned negative price sensitivity: higher average prices correspond to lower predicted choice probabilities.
# MAGIC
# MAGIC Because the synthetic data uses only price and market-level effects, the spread across markets within each alternative is modest. With real customer data and richer features, this chart helps validate that the model has learned sensible price response curves before moving to optimization.

# COMMAND ----------

# DBTITLE 1,Scatterplot: probability vs average price
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

modeled_alternatives = [alt for alt in model.alternatives if alt != model.base_alternative]
beta_lookup = dict(zip(model.feature_columns, model.beta))
asc_lookup = {alt: model.asc[idx] for idx, alt in enumerate(modeled_alternatives)}

market_price_df = (
    df[df["alternative_id"] != model.base_alternative]
    .groupby(["market_id", "alternative_id"], as_index=False)["price"]
    .mean()
    .rename(columns={"price": "avg_price"})
)

probability_curve = []
for market_id, market_slice in market_price_df.groupby("market_id"):
    market_slice = market_slice.sort_values("alternative_id")
    alt_utilities = []
    alt_rows = []

    for _, row in market_slice.iterrows():
        alt = row["alternative_id"]
        price = float(row["avg_price"])
        utility = asc_lookup[alt] + beta_lookup.get(f"price_x_{alt}", 0.0) * price
        alt_utilities.append(utility)
        alt_rows.append((alt, price))

    utilities = np.array(alt_utilities + [0.0], dtype=float)  # outside option utility = 0
    utilities -= utilities.max()
    probabilities = np.exp(utilities) / np.exp(utilities).sum()

    for idx, (alt, price) in enumerate(alt_rows):
        probability_curve.append(
            {
                "market_id": market_id,
                "alternative_id": alt,
                "avg_price": price,
                "predicted_probability": probabilities[idx],
            }
        )

probability_curve_df = pd.DataFrame(probability_curve)

fig, ax = plt.subplots(figsize=(9, 6))
for alt in modeled_alternatives:
    subset = probability_curve_df[probability_curve_df["alternative_id"] == alt]
    ax.scatter(subset["avg_price"], subset["predicted_probability"], s=80, alpha=0.8, label=alt)
    for _, row in subset.iterrows():
        ax.annotate(row["market_id"], (row["avg_price"], row["predicted_probability"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

ax.set_xlabel("Average Price")
ax.set_ylabel("Predicted Choice Probability")
ax.set_title("Predicted Probability vs. Average Price by Alternative")
ax.legend(title="Alternative")
plt.tight_layout()
plt.show()

display(probability_curve_df.sort_values(["alternative_id", "market_id"]).reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Step 7 intro
# MAGIC %md
# MAGIC ##### Step 8: Actual vs. individual-level predicted revenue
# MAGIC
# MAGIC This cell scores every occasion at its observed prices, then compares actual revenue to predicted revenue aggregated by `(market, alternative)`. Scoring at individual prices rather than market averages eliminates Jensen's inequality bias and gives an unbiased read on model calibration.
# MAGIC
# MAGIC A tight clustering around the 45-degree line indicates the model is well calibrated. Any systematic offset — predictions consistently above or below actuals — would suggest a specification problem worth investigating before running optimization.

# COMMAND ----------

# DBTITLE 1,Actual vs predicted revenue by market and alternative
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

design = artifacts["design"]
scored_df = design["frame"][["occasion_id", "market_id", "alternative_id", "price", "chosen"]].copy().reset_index(drop=True)

x = design["x"]
alt_count = len(model.alternatives)
n_occasions = scored_df["occasion_id"].nunique()
modeled_alternatives = [alt for alt in model.alternatives if alt != model.base_alternative]

x_reshaped = x.reshape(n_occasions, alt_count, -1)
utilities = x_reshaped @ model.beta

asc_design = np.zeros((alt_count, len(modeled_alternatives)), dtype=float)
for idx, alt in enumerate(model.alternatives):
    if alt != model.base_alternative:
        asc_design[idx, modeled_alternatives.index(alt)] = 1.0

utilities = utilities + asc_design @ model.asc
utilities = utilities - utilities.max(axis=1, keepdims=True)
probabilities = np.exp(utilities) / np.exp(utilities).sum(axis=1, keepdims=True)

scored_df["predicted_probability"] = probabilities.reshape(-1)
scored_df["predicted_revenue"] = scored_df["price"] * scored_df["predicted_probability"]

actual_revenue_df = (
    scored_df[(scored_df["chosen"] == 1) & (scored_df["alternative_id"] != model.base_alternative)]
    .groupby(["market_id", "alternative_id"], as_index=False)["price"]
    .sum()
    .rename(columns={"price": "actual_revenue"})
)

predicted_revenue_df = (
    scored_df[scored_df["alternative_id"] != model.base_alternative]
    .groupby(["market_id", "alternative_id"], as_index=False)["predicted_revenue"]
    .sum()
)

revenue_comparison_df = predicted_revenue_df.merge(
    actual_revenue_df,
    on=["market_id", "alternative_id"],
    how="inner",
)

fig, ax = plt.subplots(figsize=(8, 8))
for alt in modeled_alternatives:
    subset = revenue_comparison_df[revenue_comparison_df["alternative_id"] == alt]
    ax.scatter(subset["actual_revenue"], subset["predicted_revenue"], s=90, alpha=0.8, label=alt)
    for _, row in subset.iterrows():
        ax.annotate(row["market_id"], (row["actual_revenue"], row["predicted_revenue"]), fontsize=8, xytext=(4, 4), textcoords="offset points")

max_val = max(revenue_comparison_df["actual_revenue"].max(), revenue_comparison_df["predicted_revenue"].max())
ax.plot([0, max_val], [0, max_val], "k--", linewidth=1, label="Perfect prediction")
ax.set_xlabel("Actual Revenue")
ax.set_ylabel("Predicted Revenue")
ax.set_title("Actual vs. Predicted Revenue by Market and Alternative")
ax.legend()
plt.tight_layout()
plt.show()

print(f"Correlation: {revenue_comparison_df['actual_revenue'].corr(revenue_comparison_df['predicted_revenue']):.4f}")
display(revenue_comparison_df.sort_values(["alternative_id", "market_id"]).reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Step 8 intro
# MAGIC %md
# MAGIC ##### Step 9: Heatmap of optimal price changes by market and alternative
# MAGIC
# MAGIC Each cell shows the dollar difference between the optimizer's recommended price and the observed average price for that `(market, alternative)` combination. Red indicates a recommended increase; blue indicates a recommended decrease.
# MAGIC
# MAGIC In this example the rows look similar across markets because the model does not include market × alternative interaction terms — most optimization signal comes from the alternative-specific price coefficients and constants. With real data and richer features, market-specific patterns will emerge.

# COMMAND ----------

# DBTITLE 1,Heatmap of optimal price changes by market and alternative
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from discrete_choice_agent.optimize import optimize_prices_for_groups

market_recommendations = []
for market_id, market_df in df[df["alternative_id"] != model.base_alternative].groupby("market_id"):
    baseline_prices_market = market_df.groupby("alternative_id")["price"].mean().to_dict()
    price_bounds_market = (
        market_df.groupby("alternative_id")["price"]
        .agg(["min", "max"])
        .apply(lambda row: (float(row["min"]), float(row["max"])), axis=1)
        .to_dict()
    )
    market_volume = df[df["market_id"] == market_id]["occasion_id"].nunique()

    market_result = optimize_prices_for_groups(
        model=model,
        baseline_prices=baseline_prices_market,
        price_bounds=price_bounds_market,
        occasion_volume=market_volume,
    )
    market_result["market_id"] = market_id
    market_recommendations.append(market_result)

market_recommendations_df = pd.concat(market_recommendations, ignore_index=True)

heatmap_df = (
    market_recommendations_df
    .pivot(index="market_id", columns="alternative_id", values="price_change")
    .sort_index()
)

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(heatmap_df.values, cmap="RdBu_r", aspect="auto")
ax.set_xticks(range(len(heatmap_df.columns)))
ax.set_xticklabels(heatmap_df.columns)
ax.set_yticks(range(len(heatmap_df.index)))
ax.set_yticklabels(heatmap_df.index)
ax.set_xlabel("Alternative")
ax.set_ylabel("Market")
ax.set_title("Optimal Price Change by Market and Alternative")

for i in range(len(heatmap_df.index)):
    for j in range(len(heatmap_df.columns)):
        value = heatmap_df.iloc[i, j]
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="black", fontsize=9)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Price Change")
plt.tight_layout()
plt.show()

display(market_recommendations_df.sort_values(["alternative_id", "market_id"]).reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Step 9 intro
# MAGIC %md
# MAGIC ##### Step 10: Revenue lift from optimal pricing by market
# MAGIC
# MAGIC This chart compares the individual-level predicted baseline revenue in each market to the revenue implied by the optimized prices, showing both absolute lift and percent lift. It answers the key question: where is the pricing model finding the biggest opportunity?
# MAGIC
# MAGIC The bubble chart encodes occasion volume in the point size and percent lift in the color, making it easy to identify markets where high volume and strong lift coincide. The bar chart on the right ranks markets by percent lift.

# COMMAND ----------

# DBTITLE 1,Revenue lift by market
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

modeled_alternatives = [alt for alt in model.alternatives if alt != model.base_alternative]
beta_lookup = dict(zip(model.feature_columns, model.beta))
asc_lookup = {alt: model.asc[idx] for idx, alt in enumerate(modeled_alternatives)}


def expected_revenue_for_price_dict(price_dict: dict[str, float], occasion_volume: int) -> float:
    offered = [alt for alt in modeled_alternatives if alt in price_dict]
    utilities = [asc_lookup[alt] + beta_lookup.get(f"price_x_{alt}", 0.0) * price_dict[alt] for alt in offered]
    utilities = np.array(utilities + [0.0], dtype=float)
    utilities -= utilities.max()
    probabilities = np.exp(utilities) / np.exp(utilities).sum()
    seat_probabilities = probabilities[: len(offered)]
    return float(sum(price_dict[alt] * seat_probabilities[idx] for idx, alt in enumerate(offered)) * occasion_volume)

baseline_by_market = (
    scored_df[scored_df["alternative_id"] != model.base_alternative]
    .groupby("market_id", as_index=False)["predicted_revenue"]
    .sum()
    .rename(columns={"predicted_revenue": "baseline_revenue"})
)

market_summary_rows = []
for market_id, market_df in df[df["alternative_id"] != model.base_alternative].groupby("market_id"):
    baseline_prices_market = market_df.groupby("alternative_id")["price"].mean().to_dict()
    optimal_prices_market = (
        market_recommendations_df[market_recommendations_df["market_id"] == market_id]
        .set_index("alternative_id")["optimal_price"]
        .to_dict()
    )
    market_volume = df[df["market_id"] == market_id]["occasion_id"].nunique()
    optimal_revenue = expected_revenue_for_price_dict(optimal_prices_market, market_volume)
    market_summary_rows.append(
        {
            "market_id": market_id,
            "occasion_volume": market_volume,
            "optimal_revenue": optimal_revenue,
        }
    )

market_lift_df = baseline_by_market.merge(pd.DataFrame(market_summary_rows), on="market_id", how="inner")
market_lift_df["revenue_lift"] = market_lift_df["optimal_revenue"] - market_lift_df["baseline_revenue"]
market_lift_df["pct_lift"] = market_lift_df["revenue_lift"] / market_lift_df["baseline_revenue"] * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

scatter = axes[0].scatter(
    market_lift_df["baseline_revenue"],
    market_lift_df["revenue_lift"],
    s=market_lift_df["occasion_volume"] / 2,
    c=market_lift_df["pct_lift"],
    cmap="RdYlGn",
    alpha=0.8,
    edgecolors="black",
)
axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)
axes[0].set_xlabel("Individual-Level Baseline Revenue")
axes[0].set_ylabel("Revenue Lift")
axes[0].set_title("Revenue Lift by Market")
for _, row in market_lift_df.iterrows():
    axes[0].annotate(row["market_id"], (row["baseline_revenue"], row["revenue_lift"]), fontsize=9, xytext=(4, 4), textcoords="offset points")
plt.colorbar(scatter, ax=axes[0], label="Percent Lift")

market_lift_sorted = market_lift_df.sort_values("pct_lift", ascending=True)
axes[1].barh(market_lift_sorted["market_id"], market_lift_sorted["pct_lift"], color="seagreen", alpha=0.8)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("Percent Lift")
axes[1].set_title("Percent Revenue Lift by Market")

plt.tight_layout()
plt.show()

display(market_lift_df.sort_values("pct_lift", ascending=False).reset_index(drop=True))

# COMMAND ----------

# DBTITLE 1,Next steps
# MAGIC %md
# MAGIC ##### Next steps
# MAGIC
# MAGIC - Replace `generate_synthetic_choice_data` with your own long-format DataFrame.
# MAGIC - Update `ChoiceDataSpec` to match your column names.
# MAGIC - Add `market_col` or `segment_col` if your data has grouping context.
# MAGIC - Review `docs/MODELING_GUIDE.md` for guidance on data preparation, assumptions, and common pitfalls.
