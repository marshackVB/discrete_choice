# General-Purpose Discrete Choice Training Repository

This repository packages a reusable implementation pattern for training and analyzing discrete choice models in Databricks. It is intentionally domain-agnostic: the same workflow can support retail assortment, pricing, transportation, telecom plan choice, insurance product selection, digital subscription bundles, and other customer choice problems.

## When is a discrete choice model a good fit?

Discrete choice models are well suited when:

* **Customers select one option from a finite set** — a product tier, a seat category, a service plan, an insurance policy, or an offer bundle. The model is built around the structure of that decision.
* **You need to understand substitution** — when you raise the price of one option, customers don't just stop buying; some switch to cheaper alternatives. Discrete choice captures these cross-option effects in a single framework, whereas separate demand curves for each product cannot.
* **An opt-out matters** — many customers choose nothing. Including a "no purchase" alternative lets the model separately estimate how many customers leave the market entirely versus simply switch options when prices change.
* **Revenue optimization is the goal** — once the model is estimated, expected revenue for any candidate price vector is a closed-form function of the estimated parameters. This makes it straightforward to search for revenue-maximizing prices using standard optimizers.
* **You have individual-level choice observations** — the model trains on records of what each customer actually chose, alongside the prices and attributes they faced. It does not require aggregate market share data.

## Advantages over alternative approaches

| Approach | Limitation | How discrete choice improves on it |
| --- | --- | --- |
| Separate demand curves per product | Ignores cross-product substitution | All options share a single utility denominator; changing one price shifts probabilities for all options simultaneously |
| Revenue-per-unit regression | Treats volume and price independently | Models the full decision — probability of purchase and which option — in one step |
| A/B test–based elasticity | Requires live experiments; one product at a time | Estimates price sensitivity from historical observational data across all options at once |
| Rule-based pricing | Static; cannot adapt to observed demand patterns | Optimized prices are derived directly from estimated customer preferences |

## Repository layout

```text
.assistant/skills/discrete-choice/
  SKILL.md              # Genie Code agent skill — see "Installing the skill" below
src/discrete_choice_agent/
  __init__.py
  data_contract.py      # ChoiceDataSpec, validate_choice_data
  synthetic.py          # general-purpose synthetic choice data generator
  features.py           # feature engineering for long-format choice data
  model.py              # conditional logit trainer and predictor
  optimize.py           # bounded optimization utilities
  workflow.py           # high-level train/score/optimize orchestration
examples/
  Discrete Choice - Synthetic Example  # runnable end-to-end notebook
docs/
  MODELING_GUIDE.md
pyproject.toml
```

## Installing the package

After cloning the repository into a Databricks workspace, add the `src` directory to your Python path at the top of your notebook:

```python
import sys
sys.path.insert(0, "/Workspace/Users/{your-username}/{path-to-repo}/src")
```

Alternatively, install as an editable package if you prefer a standard pip install:

```bash
pip install -e /Workspace/Users/{your-username}/{path-to-repo}
```

## Installing the Genie Code skill

This repository includes a Genie Code agent skill under `.assistant/skills/discrete-choice/SKILL.md`. Installing it gives the Databricks AI assistant automatic knowledge of the discrete choice data contract, workflow steps, and common pitfalls — it loads automatically whenever a session involves discrete choice modeling topics.

**User-level skill** (available only to you):

Copy the skill folder to your personal skills directory:

```
/Users/{your-username}/.assistant/skills/discrete-choice/SKILL.md
```

**Workspace-level skill** (available to all users in the workspace):

Copy the skill folder to the workspace skills directory. This requires workspace admin access or permission to write to the shared skills folder:

```
/Workspace/.assistant/skills/discrete-choice/SKILL.md
```

You can copy the file in the Databricks workspace UI (right-click → Copy / Move) or with the CLI:

```bash
databricks workspace copy \
  /Workspace/Users/{your-username}/{path-to-repo}/.assistant/skills/discrete-choice/SKILL.md \
  /Workspace/.assistant/skills/discrete-choice/SKILL.md
```

After copying, start a new chat thread. The skill will be picked up automatically on the next session.

## Recommended workflow

1. Convert source data to long format with one row per occasion-alternative pair.
2. Validate the data contract and ensure exactly one chosen alternative per occasion.
3. Build price and context interaction features.
4. Train the conditional logit model.
5. Score baseline probabilities and expected value.
6. Run bounded optimization for a selected decision variable such as price.
7. Review lift, elasticity, and recommended actions by market or segment.

See `docs/MODELING_GUIDE.md` for full modeling guidance and `examples/Discrete Choice - Synthetic Example` for a runnable end-to-end notebook.

## Important assumptions and limitations

* The basic multinomial logit assumes independence of irrelevant alternatives (IIA)
* Optimization should stay within observed decision bounds to avoid extrapolation
* Missing price exposure for non-choosers requires an explicit assumption about what prices they faced
* Aggregate scoring at mean prices introduces Jensen's inequality bias — validate with individual-level scoring
* No capacity constraints are modeled in the optimizer by default

## Suggested extensions

* Nested logit or mixed logit for relaxing IIA
* Capacity-constrained optimization
* Inventory-aware revenue management
* Customer heterogeneity via latent classes
* Notebook wrappers for Spark-to-Pandas-to-PyTorch pipelines
* Bootstrap or Hessian-based confidence intervals on price coefficients
