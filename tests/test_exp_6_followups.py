"""Regression checks for exact RMS matching and the pooled follow-up launcher."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from config.exp_6_1 import CONFIG as POSITIVE_CONTROL
from config.exp_6_2 import CONFIG as MATCHED_STRENGTH
from config.exp_6_4 import CONFIG as ADAPTIVE_STRENGTH
from config.exp_6_5 import CONFIG as STRENGTH_ABLATION
from src.experiments.continuous_spectral import _select_by_validation_auc
from src.experiments import spectral_gain_experiment as runner
from src.models.matched_spectral_gain import MatchedSpectralGain
from src.models.spectral_transform import fit_spectral_basis


class Exp6FollowupTests(unittest.TestCase):
    def test_matched_gains_preserve_reference_rms_and_strength_while_learning(self):
        diagonal = torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0, 0.125, 1e-8]))
        tokens = torch.cat((diagonal, -diagonal)) + 0.25
        basis = fit_spectral_basis(tokens, metadata={"seed": 2026})
        mask = torch.ones((1, len(tokens)), dtype=torch.bool)
        centered = tokens - basis["mu_ref"].float()
        for budget in (0.05, 0.10):
            for kind, seed in (("spectral", 46000), ("random", 46000), ("random", 47000)):
                with self.subTest(budget=budget, kind=kind, seed=seed):
                    module = MatchedSpectralGain(tokens.shape[1], kind, budget, seed)
                    module.set_basis(basis)
                    initial = module(tokens.unsqueeze(0), mask)
                    initial[0, 0].sum().backward()
                    self.assertTrue(torch.isfinite(module.shape_offsets.grad).all())
                    self.assertGreater(module.shape_offsets.grad.norm().item(), 0)
                    with torch.no_grad():
                        module.shape_offsets.copy_(torch.tensor([-20.0, 20.0]))
                    adjusted = module(tokens.unsqueeze(0), mask).squeeze(0)
                    self.assertFalse(torch.equal(initial.squeeze(0), adjusted))
                    self.assertAlmostEqual(float((adjusted - tokens).detach().norm() / centered.norm()),
                                           budget, places=6)
                    self.assertAlmostEqual(float((adjusted - basis["mu_ref"]).detach().norm()
                                                 / centered.norm()), 1.0, places=6)
                    self.assertGreater(module.statistics()["min_gain"], 0.0)
                    self.assertEqual(module.gains().detach()[-1].item(), 1.0)

    def test_fixed_sweep_keeps_direction_and_uses_the_learned_control_start(self):
        samples = torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0, 0.125]))
        basis = fit_spectral_basis(torch.cat((samples, -samples)))
        directions = []
        for ratio in (0.025, 0.05, 0.10):
            module = MatchedSpectralGain(5, "spectral", ratio, 46000, train_direction=False)
            module.set_basis(basis)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))
            directions.append((module.gains() - module.gain_center) / module.gain_spread)
            if ratio == 0.05:
                learned = MatchedSpectralGain(5, "spectral", ratio, 46000)
                learned.set_basis(basis)
                torch.testing.assert_close(learned.gains(), module.gains(), rtol=0, atol=0)
        for direction in directions[1:]:
            torch.testing.assert_close(direction, directions[0], atol=4e-6, rtol=1e-6)

    def test_adaptive_gains_move_both_ways_and_can_return_to_exact_identity(self):
        samples = torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0, 0.125]))
        tokens = torch.cat((samples, -samples)).unsqueeze(0)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool)
        basis = fit_spectral_basis(tokens[0])
        for kind in ("spectral", "random"):
            module = MatchedSpectralGain(5, kind, 0.10, 46000, learn_strength=True)
            module.set_basis(basis)
            initial = module(tokens, mask)
            self.assertTrue(torch.equal(initial, tokens))
            initial[0, 0].sum().backward()
            self.assertTrue(torch.isfinite(module.strength_offset.grad))
            self.assertNotEqual(module.strength_offset.grad.item(), 0.0)
            with torch.no_grad():
                module.shape_offsets.fill_(20)
                for offset in (20, -20, 0):
                    module.strength_offset.fill_(offset)
                    stats = module.statistics()
                    actual = module(tokens, mask)
                    self.assertAlmostEqual(float(actual.norm() / tokens.norm()), 1, places=6)
                    self.assertAlmostEqual(float((actual - tokens).norm() / tokens.norm()),
                                           abs(stats["signed_calibration_strength"]), places=6)
                    self.assertGreater(stats["min_gain"], 0)
                    self.assertLessEqual(abs(stats["signed_calibration_strength"]), 0.100001)
                self.assertTrue(torch.equal(actual, tokens))

    def test_validation_selection_can_choose_identity_and_ignores_incomplete_seeds(self):
        names = ADAPTIVE_STRENGTH["validation_selection"]
        runs = []
        for seed, valid in ((2026, [0.8, 0.8, 0.7]), (2027, [0.8, 0.89, 0.82]), (2028, [0.8])):
            for cond, auc, test in zip(names, valid, [0.8, 0.75, 0.90]):
                runs.append({"seed": seed, "condition": cond, "checkpoint": cond + ".pt",
                             "valid_primary": {"auc": auc},
                             "test_primary": {"auc": test, "logloss": 0.5}})
        out = _select_by_validation_auc(runs, names)
        self.assertEqual(out["n_pairs"], 2)
        self.assertEqual(out["per_seed"]["2026"]["condition"], names[0])
        self.assertEqual(out["per_seed"]["2027"]["condition"], names[1])
        self.assertAlmostEqual(out["test_delta_vs_identity"]["auc"]["mean"], -0.025)
        gated = _select_by_validation_auc(runs, names[:2], ungated=names[1])
        self.assertEqual(gated["ungated_condition"], names[1])
        self.assertAlmostEqual(gated["test_delta_vs_ungated"]["auc"]["mean"], 0.025)

    def test_factorial_conditions_share_the_transform_and_freeze_the_intended_parameters(self):
        samples = torch.diag(torch.tensor([8.0, 4.0, 2.0, 1.0, 0.125]))
        basis = fit_spectral_basis(torch.cat((samples, -samples)))
        names = ("fixed_spectral", "learn_strength_only", "learn_direction_only",
                 "learn_strength_and_direction")
        gains = []
        limits = []
        for name, train_direction, train_strength in zip(names, (False, False, True, True),
                                                          (False, True, False, True)):
            spec = STRENGTH_ABLATION["conditions"][name]
            module = MatchedSpectralGain(5, spec["basis"], spec["residual_ratio"], 46000,
                                         initial_strength=spec["initial_strength"],
                                         train_direction=spec.get("train_direction", True),
                                         learn_strength=spec.get("learn_strength", False))
            module.set_basis(basis)
            self.assertEqual(module.shape_offsets.requires_grad, train_direction)
            self.assertEqual(module.strength_offset.requires_grad, train_strength)
            self.assertAlmostEqual(module.statistics()["calibration_residual_rms_ratio"], 0.025, places=6)
            gains.append(module.gains().detach())
            limits.append(module.correction_limit.item())
            if train_direction or train_strength:
                module.gains()[0].backward()
                for param in module.parameters():
                    if param.requires_grad:
                        self.assertGreater(param.grad.norm().item(), 0.0)
        for candidate in gains[1:]:
            torch.testing.assert_close(candidate, gains[0], rtol=0, atol=0)
        self.assertEqual(len(set(limits)), 1)

    def test_two_experiments_fill_four_gpu_slots_and_keep_distinct_seeds(self):
        args = Namespace(models=None, seeds=None, gpus=["0", "1", "2", "3"],
                         dataset="1k", cuda_micro_batch=512, checkpoint_template=None,
                         conditions=None, skip_existing=True, debug=False)
        launches = []

        def launch(command, env):
            launches.append((command[command.index("--exp") + 1], command[-3],
                             int(command[-1]), env["CUDA_VISIBLE_DEVICES"]))
            return Mock(poll=Mock(return_value=0))

        with tempfile.TemporaryDirectory() as directory:
            template = str(Path(directory) / "{seed}.pt")
            for seed in POSITIVE_CONTROL["seeds"]:
                Path(template.format(seed=seed)).touch()
            with (patch.dict(POSITIVE_CONTROL, checkpoint_template=template),
                  patch.object(runner.subprocess, "Popen", side_effect=launch),
                  patch.object(runner.time, "sleep")):
                runner.dispatch_gain_experiment(args, ("6_1", "6_2"))
        self.assertEqual({item[3] for item in launches[:4]}, set(args.gpus))
        self.assertEqual({item[:3] for item in launches},
                         {(exp, model, seed) for exp, model, config in
                          (("6_1", "onetrans", POSITIVE_CONTROL), ("6_2", "est", MATCHED_STRENGTH))
                          for seed in config["seeds"]})
