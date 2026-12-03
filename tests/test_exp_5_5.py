"""Exercise crossover routing without running the historical GPU jobs."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

from src.experiments import spectral_crossover as crossover


class CrossoverTests(unittest.TestCase):
    def test_both_arms_train_paired_conditions_from_the_right_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old, new = root / "old.pt", root / "new.pt"
            old.touch()
            new.touch()
            args = Namespace(arm=None, seeds=[2026], dataset="1k", device="cuda", debug=False,
                             skip_existing=False, old_checkpoint=str(old), new_checkpoint=str(new))
            calls = []
            summaries = []

            def train(condition, spec, dataset, seed, device, debug, skip, basis=None):
                cfg = crossover.spectral.EXP_4
                checkpoint = cfg["baseline_checkpoint"]
                calls.append((Path(checkpoint), spec["alpha"], cfg["training"].copy()))
                if condition == crossover.CONTROL:
                    self.assertIsNone(basis)
                    directory = root / "runs" / cfg["experiment"] / condition / f"seed_{seed}"
                    directory.mkdir(parents=True)
                    torch.save({"checkpoint": checkpoint}, directory / "spectral_basis.pt")
                else:
                    self.assertEqual(basis["checkpoint"], checkpoint)

            with (patch.dict(crossover.PATHS, results_root=root),
                  patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
                  patch.object(crossover.spectral, "run_condition_4", side_effect=train),
                  patch.object(crossover.spectral, "summarize_exp_4",
                               side_effect=lambda: summaries.append(crossover.spectral.EXP_ID))):
                crossover.run_crossover(args)
            self.assertEqual([(path, alpha) for path, alpha, _ in calls],
                             [(old, 1), (old, 0.70710678), (new, 1), (new, 0.70710678)])
            self.assertEqual(calls[0][2]["max_micro_batch"], 512)
            self.assertTrue(calls[0][2]["cuda_throughput"])
            self.assertEqual(calls[-1][2], crossover.OLD_PROFILE["training"])
            self.assertEqual(len(set(summaries)), 2)
