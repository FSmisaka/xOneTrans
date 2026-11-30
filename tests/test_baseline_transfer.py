"""Regression checks for the four spectral intervention boundaries."""

import unittest

import torch

from config.exp_4_3_continuous_representation import CONFIG
from src.models.continuous_spectral_onetrans import ContinuousSpectralOneTrans
from tests.test_exp_3 import _batch, _cfg, _vocab
from tests.test_exp_4 import _basis, _transforms


class TransferTests(unittest.TestCase):
    def test_paired_interventions(self):
        nodes = CONFIG["spectral"]["alpha_nodes"]
        basis = _basis()
        transforms = _transforms(basis, nodes)
        batch = _batch(length=23)
        for name in ("hyformer", "mixformer", "est", "tokenformer"):
            for condition in ("baseline_frozen_prefix", "global_learned_expert_mix",
                              "contextual_representation_mix", "continuous_representation_mix"):
                with self.subTest(backbone=name, condition=condition):
                    model = ContinuousSpectralOneTrans(
                        _vocab(), dict(_cfg(), backbone=name, num_layers=4),
                        CONFIG["conditions"][condition], CONFIG["spectral"])
                    model.set_spectral_basis(basis, transforms, nodes, CONFIG["spectral"]["quadrature_weights"])
                    model.freeze_prefix()
                    model.train()
                    calls = []
                    model.base.blocks[-1].register_forward_hook(lambda *args: calls.append(1))
                    out = model(batch)
                    self.assertEqual(len(calls), len(nodes) if model.kind == "expert_mix" else 1)
                    torch.testing.assert_close(out["weights"].sum(1), torch.ones_like(out["logit"]))
                    out["logit"].sum().backward()
                    self.assertIsNone(model.base.item.weight.grad)
                    self.assertIsNone(next(model.base.blocks[0].parameters()).grad)
                    self.assertTrue(any(p.grad is not None for p in model.base.blocks[-1].parameters()))
                    if model.kind == "single":
                        torch.testing.assert_close(out["logit"], model.base(batch)["logit"], atol=0, rtol=0)
                    else:
                        gate = model.global_gate if model.fusion == "global" else model.context_gate
                        self.assertGreater(gate.net[-1].weight.grad.abs().sum().item(), 0)
                    for row, length in [(0, 3), (1, 0)]:
                        single = {k: v[row:row+1] for k, v in batch.items()}
                        for k in ("hist_mask", "hist_item", "hist_action"):
                            single[k] = single[k][:, :length]
                        torch.testing.assert_close(model(single)["logit"], out["logit"][row:row+1],
                                                   atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
