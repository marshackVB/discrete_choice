from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ConditionalLogitTorch(nn.Module):
    def __init__(self, n_features: int, n_modeled_alternatives: int):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(n_features, dtype=torch.float32))
        self.asc = nn.Parameter(torch.zeros(n_modeled_alternatives, dtype=torch.float32))

    def forward(self, x: torch.Tensor, asc_design: torch.Tensor) -> torch.Tensor:
        return x @ self.beta + asc_design @ self.asc


@dataclass
class ConditionalLogitModel:
    feature_columns: list[str]
    alternatives: list[str]
    base_alternative: str
    beta: np.ndarray
    asc: np.ndarray
    device: str


def fit_conditional_logit(
    x: np.ndarray,
    y: np.ndarray,
    alternatives: list[str],
    base_alternative: str,
    feature_columns: list[str],
    max_iter: int = 200,
    device: str | None = None,
) -> tuple[ConditionalLogitModel, dict[str, float]]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_features = x.shape
    unique_alternatives = list(alternatives)
    alt_count = len(unique_alternatives)
    occasion_count = int(n_rows / alt_count)
    modeled_alternatives = [alt for alt in unique_alternatives if alt != base_alternative]

    x_tensor = torch.tensor(x.reshape(occasion_count, alt_count, n_features), dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y.reshape(occasion_count, alt_count), dtype=torch.float32, device=device)

    asc_design = np.zeros((alt_count, len(modeled_alternatives)), dtype=np.float32)
    for idx, alt in enumerate(unique_alternatives):
        if alt != base_alternative:
            asc_design[idx, modeled_alternatives.index(alt)] = 1.0
    asc_tensor = torch.tensor(asc_design, dtype=torch.float32, device=device)

    model = ConditionalLogitTorch(n_features=n_features, n_modeled_alternatives=len(modeled_alternatives)).to(device)
    optimizer = optim.LBFGS(model.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        utilities = model(x_tensor, asc_tensor)
        log_probs = torch.log_softmax(utilities, dim=1)
        loss = -(y_tensor * log_probs).sum()
        loss.backward()
        return loss

    final_loss = optimizer.step(closure)

    fitted = ConditionalLogitModel(
        feature_columns=feature_columns,
        alternatives=unique_alternatives,
        base_alternative=base_alternative,
        beta=model.beta.detach().cpu().numpy(),
        asc=model.asc.detach().cpu().numpy(),
        device=device,
    )
    metrics = {
        "loss": float(final_loss.detach().cpu().item()) if hasattr(final_loss, "detach") else float(final_loss),
        "occasion_count": float(occasion_count),
        "alternative_count": float(alt_count),
    }
    return fitted, metrics
