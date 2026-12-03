"""Check the RMS and orthogonal-basis controls used by exp 5.3 and 5.4."""

import unittest

import torch

from config.exp_5_3 import FIXED_ALPHA
from src.models.spectral_band_residual import SpectralBandResidual
from src.models.spectral_transform import (apply_spectral_transform, build_spectral_transform,
                                           fit_spectral_basis, match_spectral_rms)


class SpectralFollowupTests(unittest.TestCase):
    def setUp(self):
        centered = torch.diag(torch.tensor([10, 7, 5, 2, 1, 0.7, 1e-9]))
        self.tokens = torch.cat((centered, -centered)) + 0.25
        self.basis = fit_spectral_basis(self.tokens, metadata={"seed": 2026})

    def test_equal_rms_controls_isolate_shape_and_scale(self):
        sigma, vectors = self.basis["sigma"], self.basis["V"]
        mean = self.basis["mu_ref"]
        legacy = build_spectral_transform(sigma, vectors, FIXED_ALPHA)
        scale = match_spectral_rms(sigma, legacy, "scale_only")
        shape = match_spectral_rms(sigma, legacy, "shape_only")
        original = self.tokens.double() - mean
        actual = [apply_spectral_transform(self.tokens.double(), None, mean, tr["T"], FIXED_ALPHA) - mean
                  for tr in (legacy, scale, shape)]
        torch.testing.assert_close(actual[0].norm(), actual[1].norm())
        torch.testing.assert_close(actual[2].norm(), original.norm())
        torch.testing.assert_close(actual[1], original * (actual[0].norm() / original.norm()))
        torch.testing.assert_close(actual[2] / actual[2].norm(), actual[0] / actual[0].norm())
        self.assertLess(float(actual[0].norm()), float(original.norm()))

    def test_band_identity_gradients_span_and_matched_bound(self):
        real = SpectralBandResidual(7, "spectral", max_delta=0.1, random_seed=37000)
        random = SpectralBandResidual(7, "random", max_delta=0.1, random_seed=37000)
        original_basis = self.basis["V"].clone()
        mask = torch.ones((1, len(self.tokens)), dtype=torch.bool)
        mask[0, -1] = False
        states = self.tokens.unsqueeze(0)
        for model in (real, random):
            self.assertEqual(sum(p.numel() for p in model.parameters()), 3)
            model.set_basis(self.basis)
            initial = model(states, mask)
            torch.testing.assert_close(initial[mask], states[mask], rtol=0, atol=0)
            self.assertTrue((initial[~mask] == 0).all())
            initial[mask].square().sum().backward()
            self.assertTrue((model.offsets.grad.abs() > 0).all())
            with torch.no_grad():
                model.offsets.copy_(torch.tensor([30., -30., 0.5]))
            out = model(states, mask)
            residual = (out - states)[mask]
            centered = (states - model.mean)[mask]
            self.assertTrue((residual.norm(dim=-1) <= 0.1 * centered.norm(dim=-1) + 1e-6).all())
            torch.testing.assert_close(out[mask][:, -1], states[mask][:, -1], rtol=0, atol=0)
            self.assertLessEqual(model.statistics()["calibration_residual_rms_ratio"], 0.100001)
            torch.testing.assert_close(model.vectors.T @ model.vectors, torch.eye(7))
        torch.testing.assert_close(original_basis, self.basis["V"], rtol=0, atol=0)
        self.assertFalse(torch.equal(real.vectors, random.vectors))
        torch.testing.assert_close(real.band_membership, random.band_membership)


if __name__ == "__main__":
    unittest.main()
