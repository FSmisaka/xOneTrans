"""Sweep EST residual strength along the same frozen spectral direction."""

from copy import deepcopy

from config.exp_6 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_3"
CONFIG["backbones"] = ("est",)
CONFIG["conditions"] = {"baseline_frozen_prefix": CONFIG["conditions"]["baseline_frozen_prefix"]}
for label, ratio in (("025", 0.025), ("05", 0.05), ("10", 0.10)):
    CONFIG["conditions"][f"fixed_spectral_rms_{label}"] = {
        "kind": "matched_gain", "basis": "spectral", "residual_ratio": ratio,
        "train_direction": False,
    }
CONFIG["conditions"]["learned_spectral_rms_05"] = {
    "kind": "matched_gain", "basis": "spectral", "residual_ratio": 0.05,
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
CONFIG["paired_comparisons"] = [
    ("fixed_spectral_rms_05", "fixed_spectral_rms_025"),
    ("fixed_spectral_rms_05", "fixed_spectral_rms_10"),
    ("learned_spectral_rms_05", "fixed_spectral_rms_05"),
]
