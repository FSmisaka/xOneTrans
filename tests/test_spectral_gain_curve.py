"""Tests for the shared task-trained spectrum gain curve."""

import unittest

import torch

from src.models.spectral_gain_curve import LEGACY_ALPHA, SpectralGainCurve
from src.models.spectral_transform import (apply_spectral_transform, build_spectral_transform,
                                           fit_spectral_basis)


class SpectralGainCurveTests(unittest.TestCase):
    def setUp(self):
        centered = torch.diag(torch.tensor([8., 5., 2., 1., .3, 1e-8]))
        self.reference = torch.cat((centered, -centered)) + .25
        self.basis = fit_spectral_basis(self.reference, metadata={"seed": 2026})
        self.states = torch.randn((2, 5, 6), generator=torch.Generator().manual_seed(3))
        self.mask = torch.tensor([[True, True, False, True, False], [False] * 5])

    def test_exact_identity_and_trainable_parameters(self):
        for basis_type in ("spectral", "random", "scale"):
            with self.subTest(basis=basis_type):
                model = SpectralGainCurve(6, basis_type)
                model.set_basis(self.basis)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 1 if basis_type == "scale" else 4)
                out = model(self.states, self.mask)
                torch.testing.assert_close(out, self.states.masked_fill(~self.mask[..., None], 0),
                                           atol=0, rtol=0)
                out.square().sum().backward()
                for param in model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertTrue((param.grad.abs() > 0).all())

    def test_legacy_initialization_matches_full_transform(self):
        model = SpectralGainCurve(6, init_alpha=LEGACY_ALPHA)
        model.set_basis(self.basis)
        legacy = build_spectral_transform(self.basis["sigma"], self.basis["V"], LEGACY_ALPHA)
        expected = apply_spectral_transform(self.states, self.mask, self.basis["mu_ref"],
                                            legacy["T"], LEGACY_ALPHA)
        torch.testing.assert_close(model(self.states, self.mask), expected, atol=5e-7, rtol=2e-6)
        expected_ratio = legacy["sigma_alpha"].norm() / self.basis["sigma"].norm()
        self.assertAlmostEqual(model.statistics()["calibration_rms_ratio"], float(expected_ratio),
                               places=6)

    def test_scale_is_independent_of_shape_and_random_basis_is_reproducible(self):
        mean = self.basis["mu_ref"].float()
        centered = self.reference - mean
        rotations = []
        for basis_type in ("spectral", "random", "random", "scale"):
            with self.subTest(basis=basis_type):
                model = SpectralGainCurve(6, basis_type=basis_type)
                model.set_basis(self.basis)
                with torch.no_grad():
                    model.scale_offset.fill_(-0.4)
                    if basis_type != "scale":
                        model.shape_offsets.copy_(torch.tensor([-.2, .3, .2]))
                out = model(self.reference, torch.ones(len(self.reference), dtype=torch.bool))
                ratio = (out - mean).norm() / centered.norm()
                self.assertAlmostEqual(float(ratio.detach()),
                                       model.statistics()["calibration_rms_ratio"], places=6)
                if basis_type == "random":
                    rotations.append(model.vectors)
        torch.testing.assert_close(*rotations, atol=0, rtol=0)
        self.assertFalse(torch.allclose(rotations[0], self.basis["V"].float()))
        sigma = self.basis["sigma"]
        inactive = sigma <= sigma.max() * self.basis["metadata"]["rank_relative_tolerance"]
        torch.testing.assert_close(rotations[0][:, inactive], self.basis["V"].float()[:, inactive])

    def test_rank_one_and_bf16_remain_finite(self):
        basis = fit_spectral_basis(torch.tensor([[0., 0., 0.], [1., 1., 1.]]))
        for basis_type in ("spectral", "random"):
            model = SpectralGainCurve(3, basis_type=basis_type)
            model.set_basis(basis)
            states = torch.ones(2, 2, 3, dtype=torch.bfloat16)
            mask = torch.ones(2, 2, dtype=torch.bool)
            out = model(states, mask)
            torch.testing.assert_close(out, states, atol=0, rtol=0)
            self.assertEqual(out.dtype, states.dtype)
            out.float().sum().backward()
            self.assertTrue(torch.isfinite(model.shape_offsets.grad).all())


if __name__ == "__main__":
    unittest.main()
