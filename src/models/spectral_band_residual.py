"""Task-trained gains in three bands of a fixed history representation basis."""

import torch
from torch import nn


class SpectralBandResidual(nn.Module):
    def __init__(self, token_dim: int, basis_type: str, max_delta: float, random_seed: int):
        super().__init__()
        if basis_type not in ("spectral", "random"):
            raise ValueError(f"unknown band basis: {basis_type}")
        if not 0 < max_delta < 1:
            raise ValueError("max_delta must lie between zero and one")
        self.basis_type = basis_type
        self.max_delta = max_delta
        self.random_seed = random_seed
        self.offsets = nn.Parameter(torch.zeros(3))
        self.register_buffer("mean", torch.zeros(token_dim))
        self.register_buffer("vectors", torch.eye(token_dim))
        self.register_buffer("band_membership", torch.zeros(token_dim, 3))
        self.register_buffer("band_energy", torch.zeros(3))

    @torch.no_grad()
    def set_basis(self, basis: dict) -> None:
        sigma = basis["sigma"].detach().cpu().double()
        vectors = basis["V"].detach().cpu().double().clone()
        tolerance = float(basis.get("metadata", {}).get("rank_relative_tolerance", 1e-6))
        active = (sigma > sigma.max() * tolerance).nonzero(as_tuple=True)[0]
        if active.numel() < 3:
            raise ValueError("three spectral bands require at least three significant directions")
        membership = torch.zeros(sigma.numel(), 3, dtype=torch.float64)
        for index, band in enumerate(active.tensor_split(3)):
            membership[band, index] = 1

        energy = sigma.square() / sigma.square().sum()
        if self.basis_type == "random":
            # Rotate the same retained subspace. Both arms keep the excluded directions
            # at identity and have identical band widths and gain bounds.
            seed = int(basis.get("metadata", {}).get("seed", 0)) + self.random_seed
            generator = torch.Generator().manual_seed(seed)
            size = active.numel()
            rotation, upper = torch.linalg.qr(torch.randn(size, size, generator=generator,
                                                          dtype=torch.float64))
            rotation = rotation * torch.where(upper.diagonal() < 0, -1, 1)
            vectors[:, active] = vectors[:, active] @ rotation
            energy[active] = rotation.square().T @ energy[active]

        self.mean.copy_(basis["mu_ref"])
        self.vectors.copy_(vectors)
        self.band_membership.copy_(membership)
        self.band_energy.copy_(energy @ membership)

    def gain_delta(self):
        return self.max_delta * self.offsets.float().tanh()

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=states.device.type, enabled=False):
            vectors = self.vectors.float()
            projected = (states.float() - self.mean.float()) @ vectors
            gain_delta = self.band_membership.float() @ self.gain_delta()
            residual = (projected * gain_delta) @ vectors.T
        return (states + residual.to(states.dtype)).masked_fill(~mask.bool().unsqueeze(-1), 0)

    @torch.no_grad()
    def statistics(self) -> dict:
        delta = self.gain_delta()
        energy = self.band_energy.float()
        return {
            **{f"{band}_gain": float(gain) for band, gain in
               zip(("strong", "middle", "weak"), (1 + delta).cpu().tolist())},
            "calibration_rms_ratio": float((1 + (energy * (2 * delta + delta.square())).sum()).sqrt()),
            "calibration_residual_rms_ratio": float((energy * delta.square()).sum().sqrt()),
        }
