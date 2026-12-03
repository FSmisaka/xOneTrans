"""Learn one bounded spectral exponent for each input."""

import math

import torch
from torch import nn

from src.models.onetrans_diagnostic import MLPBlock


class ConditionalSpectralTransform(nn.Module):
    def __init__(
        self, token_dim: int, context_dim: int, mode: str, max_abs_log_alpha: float,
        hidden_dim: int, activation: str, dropout: float,
    ):
        super().__init__()
        if mode not in ("global", "contextual"):
            raise ValueError(f"unknown learned alpha mode: {mode}")
        if not math.isfinite(max_abs_log_alpha) or max_abs_log_alpha <= 0:
            raise ValueError("max_abs_log_alpha must be positive and finite")
        self.max_abs_log_alpha = max_abs_log_alpha
        self.bias = nn.Parameter(torch.zeros(()))
        self.context_net = None
        if mode == "contextual":
            readout = nn.Linear(hidden_dim, 1, bias=False)
            nn.init.zeros_(readout.weight)
            self.context_net = nn.Sequential(
                MLPBlock(context_dim, [hidden_dim], hidden_activations=activation,
                         dropout_rates=dropout),
                readout,
            )

        self.register_buffer("mean", torch.zeros(token_dim))
        self.register_buffer("vectors", torch.eye(token_dim))
        self.register_buffer("log_sigma", torch.zeros(token_dim))
        self.register_buffer("significant", torch.ones(token_dim, dtype=torch.bool))

    def predict_log_alpha(self, context: torch.Tensor) -> torch.Tensor:
        offset = self.bias.float().expand(context.shape[0])
        if self.context_net is not None:
            offset = offset + self.context_net(context).squeeze(-1).float()
        return self.max_abs_log_alpha * torch.tanh(offset)

    @torch.no_grad()
    def set_basis(self, basis: dict) -> None:
        sigma = basis["sigma"]
        if (sigma.shape != self.log_sigma.shape or basis["V"].shape != self.vectors.shape
                or basis["mu_ref"].shape != self.mean.shape):
            raise ValueError("spectral basis dimensions must match token_dim")
        tolerance = float(basis.get("metadata", {}).get("rank_relative_tolerance", 1e-6))
        sigma_max = sigma.max()
        significant = sigma > sigma_max * tolerance
        if not significant.any():
            raise ValueError("learned alpha requires significant spectral directions")
        # Scaling every singular value by a common factor leaves the ratios invariant.
        relative_sigma = torch.where(significant, sigma / sigma_max, 1.0)
        self.log_sigma.copy_(relative_sigma.log())
        self.significant.copy_(significant)
        self.mean.copy_(basis["mu_ref"])
        self.vectors.copy_(basis["V"])

    def forward(
        self, states: torch.Tensor, mask: torch.Tensor, log_alpha: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=states.device.type, enabled=False):
            log_sigma = self.log_sigma.float()
            delta = torch.expm1(log_alpha.float()).unsqueeze(-1) * log_sigma
            inactive = ~self.significant
            reference = log_sigma.expand_as(delta).masked_fill(inactive, -torch.inf)
            tempered = (log_sigma + delta).masked_fill(inactive, -torch.inf)
            log_ratio = delta + (
                reference.logsumexp(dim=-1, keepdim=True)
                - tempered.logsumexp(dim=-1, keepdim=True)
            )
            # The residual is exactly zero at alpha=1 and in every discarded direction.
            adjustment = torch.expm1(log_ratio.masked_fill(inactive, 0))
            vectors = self.vectors.float()
            spectrum = (states.float() - self.mean.float()) @ vectors
            residual = (spectrum * adjustment.unsqueeze(1)) @ vectors.transpose(0, 1)
        return (states + residual.to(states.dtype)).masked_fill(~mask.bool().unsqueeze(-1), 0)
