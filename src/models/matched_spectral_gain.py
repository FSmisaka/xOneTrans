"""Learn a gain direction at a fixed reference RMS and perturbation strength."""

import math

import torch
from torch import nn

from src.models.spectral_gain_curve import SpectralGainCurve


class MatchedSpectralGain(SpectralGainCurve):
    def __init__(self, token_dim, basis_type, residual_ratio, random_seed):
        if basis_type not in ("spectral", "random"):
            raise ValueError("matched gain requires a spectral or random basis")
        if not 0 < residual_ratio < 1:
            raise ValueError("residual_ratio must be between zero and one")
        super().__init__(token_dim, basis_type=basis_type, random_seed=random_seed)
        del self.scale_offset
        self.shape_offsets = nn.Parameter(torch.zeros(2))
        self.residual_ratio = residual_ratio
        self.register_buffer("gain_center", torch.ones(()))
        self.register_buffer("gain_spread", torch.zeros(()))
        self.register_buffer("correction_limit", torch.ones(()))

    @torch.no_grad()
    def set_basis(self, basis):
        super().set_basis(basis)
        active = self.active.cpu()
        energy = self.energy.cpu().double()
        active_fraction = float(energy[active].sum() / energy.sum())
        weights = energy[active] / energy[active].sum()
        profiles = self.features.cpu().double()[active].clone()
        profiles[:, 0].neg_()  # Start by giving weaker directions more relative gain.
        profiles -= (weights @ profiles).unsqueeze(0)

        # Weighted Gram-Schmidt keeps the corrections mean-free and independent of the anchor.
        directions = []
        for profile in profiles.T:
            direction = profile.clone()
            for previous in directions:
                direction -= (weights * direction * previous).sum() * previous
            norm = (weights * direction.square()).sum().sqrt()
            if norm <= 1e-8:
                raise ValueError("matched gain needs three independent spectral contrasts")
            directions.append(direction / norm)
        profiles = torch.stack(directions, dim=1)

        active_ratio = self.residual_ratio / math.sqrt(active_fraction)
        center = 1 - active_ratio ** 2 / 2
        spread = math.sqrt(1 - center ** 2)
        # The vector [1, c2, c3] has norm >= 1. Limit corrections so the
        # resulting gains stay positive before and after that normalization.
        margin = center / spread + profiles[:, 0]
        if bool((margin <= 0).any()):
            raise ValueError("the starting contrast is too strong for this residual budget")
        variation = profiles[:, 1:].abs().sum(dim=1).clamp_min(1e-12)
        limit = min(1.0, 0.95 * float((margin / variation).min()))

        fitted = torch.zeros_like(self.features, device="cpu")
        fitted[active] = profiles.to(fitted.dtype)
        self.features.copy_(fitted)
        self.gain_center.fill_(center)
        self.gain_spread.fill_(spread)
        self.correction_limit.fill_(limit)

    def _corrections(self):
        return self.correction_limit * self.shape_offsets.float().tanh()

    def gains(self):
        corrections = self._corrections()
        direction = self.features[:, 0] + self.features[:, 1:] @ corrections
        direction = direction * (1 + corrections.square().sum()).rsqrt()
        active_gains = self.gain_center + self.gain_spread * direction
        return torch.where(self.active, active_gains, 1.0)

    @torch.no_grad()
    def statistics(self):
        gains = self.gains()
        weights = self.energy / self.energy.sum()
        quadratic, cubic = self._corrections().tolist()
        return {
            "calibration_rms_ratio": float((weights * gains.square()).sum().sqrt()),
            "calibration_residual_rms_ratio": float((weights * (gains - 1).square()).sum().sqrt()),
            "target_residual_rms_ratio": self.residual_ratio,
            "min_gain": float(gains.min()),
            "max_gain": float(gains.max()),
            "quadratic_correction": quadratic,
            "cubic_correction": cubic,
            "correction_limit": float(self.correction_limit),
        }
