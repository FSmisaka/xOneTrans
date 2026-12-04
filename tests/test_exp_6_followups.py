"""Regression checks for exact RMS matching and the pooled follow-up launcher."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from config.exp_6_1 import CONFIG as POSITIVE_CONTROL
from config.exp_6_2 import CONFIG as MATCHED_STRENGTH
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
