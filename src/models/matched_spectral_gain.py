"""Fit gain directions with fixed reference RMS and controlled residual strength."""

import math

import torch
from torch import nn

from src.models.spectral_gain_curve import SpectralGainCurve


class MatchedSpectralGain(SpectralGainCurve):
    def __init__(self, token_dim, basis_type, residual_ratio, random_seed, *,
                 train_direction=True, learn_strength=False, initial_strength=None):
        if basis_type not in ("spectral", "random"):
            raise ValueError("matched gain requires a spectral or random basis")
        if not 0 < residual_ratio < 1:
            raise ValueError("residual_ratio must be between zero and one")
        if initial_strength is not None and not abs(initial_strength) < residual_ratio:
            raise ValueError("initial_strength must lie strictly inside the residual cap")
        super().__init__(token_dim, basis_type=basis_type, random_seed=random_seed)
        del self.scale_offset
        self.shape_offsets = nn.Parameter(torch.zeros(2), requires_grad=train_direction)
        self.residual_ratio = residual_ratio
        self.initial_strength = initial_strength
        # Fixed-strength ablations use the same signed geometry as their
        # adaptive counterparts, with the strength parameter frozen.
        self.strength_offset = None
        if learn_strength or initial_strength is not None:
            self.strength_offset = nn.Parameter(torch.zeros(()), requires_grad=learn_strength)
            self.register_buffer("strength_cap", torch.tensor(residual_ratio))
            self.register_buffer("active_energy_root", torch.ones(()))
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

        active_energy_root = math.sqrt(active_fraction)
        active_ratio = self.residual_ratio / active_energy_root
        anchor = profiles[:, 0]
        if self.strength_offset is not None:
            # Bound both signs of the learned step. For a unit-strength direction
            # with absolute maximum M, 1 - r²/2 - r M bounds its minimum gain.
            maximum = float(anchor.abs().max())
            safe_ratio = 0.95 * 2 / (math.hypot(maximum, math.sqrt(2)) + maximum)
            active_ratio = min(active_ratio, safe_ratio)
            cap = active_ratio * active_energy_root
            self.strength_cap.fill_(cap)
            self.active_energy_root.fill_(active_energy_root)
            if self.initial_strength is not None:
                if abs(self.initial_strength) >= cap:
                    raise ValueError("initial_strength exceeds the positive-gain cap for this basis")
                self.strength_offset.fill_(math.atanh(self.initial_strength / cap))
            anchor = -anchor.abs()
        center = 1 - active_ratio ** 2 / 2
        spread = math.sqrt(1 - center ** 2)
        # The vector [1, c2, c3] has norm >= 1. Limit corrections so the
        # resulting gains stay positive before and after that normalization.
        margin = center / spread + anchor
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
        if self.strength_offset is None:
            center, spread = self.gain_center, self.gain_spread
        else:
            # A signed step gives exact identity and a nonzero derivative at zero.
            ratio = self._signed_strength() / self.active_energy_root
            center = 1 - ratio.square() / 2
            spread = ratio * (1 - ratio.square() / 4).sqrt()
        active_gains = center + spread * direction
        return torch.where(self.active, active_gains, 1.0)

    def _signed_strength(self):
        return self.strength_cap * self.strength_offset.float().tanh()

    @torch.no_grad()
    def statistics(self):
        gains = self.gains()
        weights = self.energy / self.energy.sum()
        quadratic, cubic = self._corrections().tolist()
        result = {
            "calibration_rms_ratio": float((weights * gains.square()).sum().sqrt()),
            "calibration_residual_rms_ratio": float((weights * (gains - 1).square()).sum().sqrt()),
            "min_gain": float(gains.min()),
            "max_gain": float(gains.max()),
            "quadratic_correction": quadratic,
            "cubic_correction": cubic,
            "correction_limit": float(self.correction_limit),
        }
        if self.strength_offset is None:
            result["target_residual_rms_ratio"] = self.residual_ratio
        else:
            result.update(
                requested_residual_rms_cap=self.residual_ratio,
                effective_residual_rms_cap=float(self.strength_cap),
                signed_calibration_strength=float(self._signed_strength()),
            )
            if self.initial_strength is not None:
                result["initial_signed_calibration_strength"] = self.initial_strength
        return result
