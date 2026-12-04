"""Integration checks for the exp6 adapter across the supported backbones."""

import unittest
from argparse import Namespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from config.exp_6 import CONFIG
from src.experiments import spectral_gain_experiment
from src.models.continuous_spectral_onetrans import ContinuousSpectralOneTrans
from src.models.ranking_baselines import MODELS
from tests.test_exp_3 import _batch, _cfg, _vocab
from tests.test_exp_4 import _basis, _transforms


class Exp6DispatchTests(unittest.TestCase):
    def test_fast_gpu_pulls_next_seed_while_other_gpu_is_busy(self):
        args = Namespace(models=["onetrans", "mixformer"], seeds=[2026, 2027], gpus=["2", "3"],
                         dataset="1k", cuda_micro_batch=1024, checkpoint_template=None,
                         conditions=["learned_spectral_gain"], skip_existing=True, debug=False)
        launches = []

        def launch(command, env):
            gpu = env["CUDA_VISIBLE_DEVICES"]
            launches.append((gpu, command[-3], command[-1]))
            self.assertIn("--skip-existing", command)
            self.assertNotIn("--gpus", command)
            self.assertEqual(command[command.index("--cuda-micro-batch") + 1], "1024")
            statuses = (None, None, None, 0) if gpu == "2" else (0,)
            return Mock(poll=Mock(side_effect=statuses))

        with (patch.object(spectral_gain_experiment.subprocess, "Popen", side_effect=launch),
              patch.object(spectral_gain_experiment.time, "sleep")):
            spectral_gain_experiment.dispatch_gain_experiment(args)

        self.assertEqual(launches, [("2", "onetrans", "2026"), ("3", "mixformer", "2026"),
                                   ("3", "onetrans", "2027"), ("3", "mixformer", "2027")])


class Exp6IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.spectral = CONFIG["spectral"]
        self.basis = _basis()
        self.transforms = _transforms(self.basis, self.spectral["alpha_nodes"])
        self.batch = _batch(length=23)

    def make_model(self, backbone, condition, set_basis=True):
        model = ContinuousSpectralOneTrans(
            _vocab(), dict(_cfg(), backbone=backbone, num_layers=4),
            CONFIG["conditions"][condition], self.spectral)
        if set_basis:
            model.set_spectral_basis(self.basis, self.transforms, self.spectral["alpha_nodes"],
                                     self.spectral["quadrature_weights"])
        model.freeze_prefix()
        return model

    def test_identity_gradient_and_checkpoint_for_every_backbone(self):
        for backbone in ("onetrans", *MODELS):
            with self.subTest(backbone=backbone):
                model = self.make_model(backbone, "learned_spectral_gain").eval()
                with torch.no_grad():
                    expected = model.base(self.batch)["logit"]
                with patch.object(model.base, "final_layer",
                                  wraps=model.base.final_layer) as final_layer:
                    initial = model(self.batch, return_states=True)
                    final_layer.assert_called_once()
                torch.testing.assert_close(initial["logit"], expected, rtol=0, atol=0)
                valid = self.batch["hist_mask"].bool()
                torch.testing.assert_close(initial["s_adapted"][valid], initial["s_pre"][valid],
                                           rtol=0, atol=0)
                self.assertEqual(torch.count_nonzero(initial["s_adapted"][~valid]).item(), 0)

                model.train()
                adapter_parameters = list(model.gain_transform.parameters())
                optimizer = torch.optim.SGD(adapter_parameters, lr=1.0)
                out = model(self.batch)
                F.binary_cross_entropy_with_logits(out["logit"], self.batch["label"]).backward()
                for param in adapter_parameters:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(torch.count_nonzero(model.gain_transform.shape_offsets.grad).item(), 0)
                tail_ids = {id(param) for module in model.base.spectral_trainable_modules()
                            for param in module.parameters()}
                for param in model.base.parameters():
                    self.assertEqual(param.requires_grad, id(param) in tail_ids)
                    if not param.requires_grad:
                        self.assertIsNone(param.grad)
                optimizer.step()

                restored = self.make_model(backbone, "learned_spectral_gain", set_basis=False)
                restored.load_state_dict(model.state_dict())
                model.eval()
                restored.eval()
                with torch.no_grad():
                    adapted = model(self.batch, return_states=True)
                    reloaded = restored(self.batch, return_states=True)
                self.assertFalse(torch.equal(initial["s_adapted"], adapted["s_adapted"]))
                for key in ("logit", "s_adapted", "s_final_adapted"):
                    torch.testing.assert_close(reloaded[key], adapted[key], rtol=0, atol=0)

    def test_warm_start_matches_the_fixed_transform_for_every_backbone(self):
        for backbone in ("onetrans", *MODELS):
            with self.subTest(backbone=backbone):
                fixed = self.make_model(backbone, "fixed_alpha_0.70710678").eval()
                warm = self.make_model(backbone, "warm_started_spectral_gain").eval()
                warm.base.load_state_dict(fixed.base.state_dict())
                with torch.no_grad():
                    expected = fixed(self.batch, return_states=True)
                    actual = warm(self.batch, return_states=True)
                torch.testing.assert_close(actual["s_adapted"], expected["s_alpha"][:, 0],
                                           atol=5e-6, rtol=1e-6)
                torch.testing.assert_close(actual["logit"], expected["logit"],
                                           atol=5e-6, rtol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
