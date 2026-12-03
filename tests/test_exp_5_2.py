"""Tests for the learnable spectrum and paired model interventions."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from src.data.dataset import KuaiRandSequenceDataset, UserHistoryStore, collate_batch
from src.models.conditional_spectral_transform import ConditionalSpectralTransform
from src.models.continuous_spectral_onetrans import ContinuousSpectralOneTrans
from src.models.ranking_baselines import MODELS
from src.models.spectral_transform import apply_spectral_transform, build_spectral_transform
from tests.test_exp_3 import _batch, _cfg, _vocab
from tests.test_exp_4 import _basis, _transforms


MAX_LOG_ALPHA = math.log(8.0)


class KuaiRandBatchTests(unittest.TestCase):
    def test_vectorized_batch_matches_individual_rows(self):
        history = UserHistoryStore.__new__(UserHistoryStore)
        history.offsets = np.array([0, 3, 3, 5])
        history.items = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        history.actions = np.array([6, 7, 8, 9, 10], dtype=np.int32)
        dataset = KuaiRandSequenceDataset.__new__(KuaiRandSequenceDataset)
        dataset.data = SimpleNamespace(history=history)
        dataset.transform = dataset.shuffle_history_seed = None
        dataset.max_len = 2
        dataset.user_index = np.array([0, 1, 2, 0])
        dataset.position = np.array([3, 0, 1, 1])
        dataset.item_index = np.array([2, 5, 1, 3])
        dataset.label = np.array([1, 0, 0, 1], dtype=np.float32)
        dataset.user_cols = {"user_feature": np.array([1, 2, 3, 1])}
        dataset.ctx_cols = dataset.item_cols = {}
        for rows in ([1], [2, 0, 1, 2, 3]):
            expected = collate_batch([dataset[i] for i in rows])
            actual = dataset.collate_indices(rows)
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                torch.testing.assert_close(actual[key], value, rtol=0, atol=0)


class ConditionalSpectralTransformTests(unittest.TestCase):
    def setUp(self):
        self.basis = {
            "mu_ref": torch.tensor([0.5, -0.25, 1.0, 2.0]),
            "V": torch.eye(4),
            "sigma": torch.tensor([8.0, 2.0, 1e-8, 0.0]),
            "metadata": {"rank_relative_tolerance": 1e-6},
        }
        self.controller = ConditionalSpectralTransform(
            token_dim=4, context_dim=6, mode="contextual", max_abs_log_alpha=MAX_LOG_ALPHA,
            hidden_dim=4, activation="ReLU", dropout=0.0)
        self.controller.set_basis(self.basis)
        self.states = torch.tensor([
            [[4.0, -1.0, 9.0, 17.0], [6.0, 1.0, 8.0, 3.0]],
            [[2.0, -0.5, 11.0, 6.0], [1.0, 1.0, 3.0, -4.0]],
            [[1.0, -5.0, 1.0, 5.0], [2.0, 4.0, 9.0, 7.0]],
        ])
        self.mask = torch.tensor([[True, True], [True, False], [False, False]])

    def test_identity_keeps_nonzero_alpha_gradient(self):
        context = torch.ones(3, 6)
        log_alpha = self.controller.predict_log_alpha(context)
        self.assertEqual(tuple(log_alpha.shape), (3,))
        self.assertTrue(torch.equal(log_alpha, torch.zeros_like(log_alpha)))
        log_alpha.retain_grad()
        out = self.controller(self.states, self.mask, log_alpha)
        self.assertTrue(torch.equal(out, self.states * self.mask.unsqueeze(-1)))

        # A single active coordinate has nonzero slope at the identity point.
        out[0, 0, 0].backward()
        step = torch.tensor([1e-3, 0.0, 0.0])
        with torch.no_grad():
            above = self.controller(self.states, self.mask, log_alpha + step)
            below = self.controller(self.states, self.mask, log_alpha - step)
        numerical_slope = (above[0, 0, 0] - below[0, 0, 0]) / (2 * step[0])
        torch.testing.assert_close(log_alpha.grad[0], numerical_slope, atol=2e-4, rtol=2e-3)
        self.assertGreater(log_alpha.grad[0].item(), 0.1)

    def test_nonidentity_keeps_inactive_directions_and_padding(self):
        log_alpha = torch.tensor([math.log(0.5), math.log(2.0), 0.0])
        out = self.controller(self.states, self.mask, log_alpha)
        self.assertFalse(torch.equal(out[0, :, :2], self.states[0, :, :2]))
        self.assertTrue(torch.equal(out[self.mask][:, 2:], self.states[self.mask][:, 2:]))
        self.assertTrue(torch.equal(out[~self.mask], torch.zeros_like(out[~self.mask])))
        for index in range(self.states.shape[0]):
            alone = self.controller(
                self.states[index:index + 1], self.mask[index:index + 1],
                log_alpha[index:index + 1])
            torch.testing.assert_close(alone[0], out[index])
        changed_padding = self.states.masked_fill(~self.mask.unsqueeze(-1), 500.0)
        torch.testing.assert_close(
            self.controller(changed_padding, self.mask, log_alpha), out)

    def test_contextual_alpha_can_learn_distinct_values(self):
        torch.manual_seed(11)
        controller = ConditionalSpectralTransform(
            token_dim=4, context_dim=6, mode="contextual", max_abs_log_alpha=MAX_LOG_ALPHA,
            hidden_dim=4, activation="ReLU", dropout=0.0)
        context = torch.stack([torch.ones(6), -torch.ones(6)])
        before = controller.predict_log_alpha(context)
        optimizer = torch.optim.SGD(controller.parameters(), lr=0.1)
        (before[1] - before[0]).backward()
        optimizer.step()
        after = controller.predict_log_alpha(context)
        self.assertGreater(after[0].item(), after[1].item())

    def test_full_rank_matches_existing_spectrum(self):
        self.basis["sigma"] = torch.tensor([8.0, 2.0, 1.0, 0.5], dtype=torch.float64)
        self.controller.set_basis(self.basis)
        alphas = [0.5, 2.0, 1.0]
        actual = self.controller(self.states, self.mask, torch.log(torch.tensor(alphas)))
        expected = torch.stack([
            apply_spectral_transform(
                self.states[i], self.mask[i], self.basis["mu_ref"],
                build_spectral_transform(self.basis["sigma"], self.basis["V"], alpha)["T"],
                alpha=alpha)
            for i, alpha in enumerate(alphas)
        ])
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-6)


class LearnedAlphaModelTests(unittest.TestCase):
    def test_paired_forward_gradient_and_checkpoint_for_all_backbones(self):
        spectral_cfg = {
            "alpha_nodes": [1.0],
            "quadrature_weights": [1.0],
            "learned_alpha": {"max_abs_log_alpha": MAX_LOG_ALPHA},
        }
        basis = _basis()
        transforms = _transforms(basis, [1.0])
        batch = _batch(length=23)
        override = torch.linspace(-0.5, 0.5, batch["label"].numel())
        for backbone in ("onetrans", *MODELS):
            for kind in ("global_learned_alpha", "contextual_learned_alpha"):
                with self.subTest(backbone=backbone, kind=kind):
                    cfg = dict(_cfg(), backbone=backbone, num_layers=4)
                    cond = {"kind": kind}
                    model = ContinuousSpectralOneTrans(
                        _vocab(), cfg, cond, spectral_cfg, gate_hidden_dim=8)
                    model.set_spectral_basis(basis, transforms, [1.0], [1.0])
                    model.freeze_prefix()
                    model.eval()
                    with torch.no_grad():
                        baseline = model.base(batch)["logit"]
                    with patch.object(model, "_final", wraps=model._final) as final:
                        out = model(batch)
                        final.assert_called_once()
                    self.assertTrue(torch.equal(out["logit"], baseline))
                    self.assertTrue(torch.equal(out["learned_alpha"], torch.ones_like(baseline)))
                    F.binary_cross_entropy_with_logits(out["logit"], batch["label"]).backward()

                    trainable_ids = {
                        id(p) for module in model.base.spectral_trainable_modules()
                        for p in module.parameters()
                    }
                    for parameter in model.base.parameters():
                        if id(parameter) not in trainable_ids:
                            self.assertFalse(parameter.requires_grad)
                            self.assertIsNone(parameter.grad)
                    self.assertTrue(any(p.grad is not None for p in model.base.tower.parameters()))
                    alpha_grads = [
                        p.grad for name, p in model.named_parameters()
                        if not name.startswith("base.") and p.grad is not None
                    ]
                    self.assertTrue(any(grad.abs().sum() > 0 for grad in alpha_grads))
                    self.assertTrue(all(torch.isfinite(grad).all() for grad in alpha_grads))

                    restored = ContinuousSpectralOneTrans(
                        _vocab(), cfg, cond, spectral_cfg, gate_hidden_dim=8)
                    restored.load_state_dict(model.state_dict())
                    restored.eval()
                    with torch.no_grad():
                        changed = model(batch, log_alpha_override=override)
                        reloaded = restored(batch, log_alpha_override=override)
                    torch.testing.assert_close(changed["learned_alpha"], override.exp())
                    self.assertTrue(torch.equal(changed["logit"], reloaded["logit"]))
                    self.assertFalse(torch.equal(changed["logit"], baseline))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
