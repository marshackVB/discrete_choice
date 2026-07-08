# Eagerly import only lightweight modules (numpy/pandas only).
# Heavy dependencies (torch, scipy) are imported lazily by the caller
# to avoid forcing installation on environments that only need data
# preparation or synthetic data generation.
from .data_contract import ChoiceDataSpec, validate_choice_data
from .features import build_design_matrices

__all__ = [
    "ChoiceDataSpec",
    "validate_choice_data",
    "build_design_matrices",
    # Torch/scipy-dependent — import directly from submodule:
    # from discrete_choice_agent.model import ConditionalLogitModel, fit_conditional_logit
    # from discrete_choice_agent.optimize import optimize_prices_for_groups
    # from discrete_choice_agent.workflow import train_choice_workflow
]
