"""Learn a smooth gain curve over a fixed train-reference spectrum."""

import math

import torch
from torch import nn

from src.models.spectral_transform import build_spectral_transform


LEGACY_ALPHA = 0.70710678
POWER_LIMIT = 0.75
CORRECTION_LIMIT = 1.0


class SpectralGainCurve(nn.Module):
    def __init__(self, token_dim, basis_type="spectral", init_alpha=1.0, random_seed=46000):
        super().__init__()
        if basis_type not in ("spectral", "random", "scale"):
            raise ValueError(f"unknown gain curve basis: {basis_type}")
        if init_alpha not in (1.0, LEGACY_ALPHA):
            raise ValueError(f"expected an identity or legacy ({LEGACY_ALPHA}) initialization")
        if basis_type != "spectral" and init_alpha != 1.0:
            raise ValueError("only the spectral curve supports the legacy initialization")
        self.basis_type = basis_type
        self.init_alpha = init_alpha
        self.random_seed = random_seed
        self.log_rms_limit = math.log(max(4.0, math.sqrt(token_dim)))
        self.scale_offset = nn.Parameter(torch.zeros(()))
        self.register_buffer("mean", torch.zeros(token_dim))
        if basis_type != "scale":
            tilt = math.atanh((init_alpha - 1.0) / POWER_LIMIT)
            self.shape_offsets = nn.Parameter(torch.tensor([tilt, 0.0, 0.0]))
            self.register_buffer("vectors", torch.eye(token_dim))
            self.register_buffer("features", torch.zeros(token_dim, 3))
            self.register_buffer("active", torch.ones(token_dim, dtype=torch.bool))
            self.register_buffer("energy", torch.full((token_dim,), 1.0 / token_dim))

    @torch.no_grad()
    def set_basis(self, basis: dict) -> None:
        self.mean.copy_(basis["mu_ref"])
        if self.basis_type == "scale":
            return
        sigma = basis["sigma"].detach().cpu().double()
        vectors = basis["V"].detach().cpu().double().clone()
        metadata = basis.get("metadata", {})
        tolerance = float(metadata.get("rank_relative_tolerance", 1e-6))
        active = sigma > sigma.max() * tolerance
        if not active.any():
            raise ValueError("gain curve requires at least one significant direction")
        relative_sigma = sigma / sigma.max()
        log_sigma = relative_sigma[active].log()
        # Legendre P2 and P3 model smooth departures from the power-law tilt.
        coordinate = 1 + 2 * log_sigma / log_sigma.abs().max().clamp_min(1e-6)
        features = torch.zeros_like(self.features, device="cpu", dtype=torch.float64)
        features[active] = torch.stack((log_sigma, (3 * coordinate.square() - 1) / 2,
                                        (5 * coordinate.pow(3) - 3 * coordinate) / 2), dim=-1)
        energy = relative_sigma.square()
        energy /= energy.sum()
        if self.basis_type == "random":
            seed = int(metadata.get("seed", 0)) + self.random_seed
            generator = torch.Generator().manual_seed(seed)
            size = log_sigma.numel()
            rotation, upper = torch.linalg.qr(torch.randn(size, size, generator=generator,
                                                          dtype=torch.float64))
            rotation = rotation * torch.where(upper.diagonal() < 0, -1, 1)
            vectors[:, active] = vectors[:, active] @ rotation
            energy[active] = rotation.square().T @ energy[active]
        self.vectors.copy_(vectors)
        self.features.copy_(features)
        self.active.copy_(active)
        self.energy.copy_(energy)

        if self.init_alpha == LEGACY_ALPHA:
            legacy = build_spectral_transform(sigma, vectors, LEGACY_ALPHA,
                                              rank_relative_tolerance=tolerance)
            rms_ratio = legacy["sigma_alpha"].norm() / sigma.norm()
            self.scale_offset.copy_((rms_ratio.log() / self.log_rms_limit).atanh())

    def _rms_gain(self) -> torch.Tensor:
        return (self.log_rms_limit * self.scale_offset.float().tanh()).exp()

    def _coefficients(self):
        tilt, quadratic, cubic = self.shape_offsets.float().tanh().unbind()
        return torch.stack((POWER_LIMIT * tilt, CORRECTION_LIMIT * quadratic,
                            CORRECTION_LIMIT * cubic))

    def gains(self) -> torch.Tensor:
        rms_gain = self._rms_gain()
        if self.basis_type == "scale":
            return rms_gain.expand(self.mean.numel())
        coefficients = self._coefficients()
        raw = (self.features.float() @ coefficients).exp()
        # Legacy power-law suppresses the excluded subspace. This tapers it
        # from identity to zero at the legacy tilt, in the same curve family.
        tail = (1 - (coefficients[0] / (1 - LEGACY_ALPHA)).square()).clamp_min(0).square()
        raw = torch.where(self.active, raw, tail)
        energy = self.energy.float()
        shape_rms = ((energy * raw.square()).sum() / energy.sum()).sqrt()
        return rms_gain * (raw / shape_rms)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=states.device.type, enabled=False):
            centered = states.float() - self.mean.float()
            if self.basis_type == "scale":
                residual = centered * (self._rms_gain() - 1)
            else:
                vectors = self.vectors.float()
                matrix = (vectors * (self.gains() - 1)) @ vectors.T
                residual = centered @ matrix
            adapted = (states + residual).to(states.dtype)
        return adapted.masked_fill(~mask.bool().unsqueeze(-1), 0)

    @torch.no_grad()
    def statistics(self) -> dict:
        gains = self.gains()
        rms = self._rms_gain()
        delta = gains - 1
        if self.basis_type == "scale":
            residual_rms = delta[0].abs()
        else:
            residual_rms = ((self.energy * delta.square()).sum() / self.energy.sum()).sqrt()
        result = {
            "calibration_rms_ratio": float(rms),
            "calibration_residual_rms_ratio": float(residual_rms),
            "min_gain": float(gains.min()),
            "max_gain": float(gains.max()),
        }
        if self.basis_type != "scale":
            tilt, quadratic, cubic = self._coefficients().tolist()
            result.update(power_exponent=1 + tilt, quadratic_gain=quadratic, cubic_gain=cubic)
        return result
