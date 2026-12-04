"""Isolate the effects of strength, direction and validation-based fallback."""

from copy import deepcopy

from config.exp_6 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_5"
CONFIG["default_backbones"] = ("est", "onetrans")
BASELINE = "baseline_frozen_prefix"
COMMON = {"kind": "matched_gain", "basis": "spectral", "residual_ratio": 0.05,
          "initial_strength": 0.025}
CONFIG["conditions"] = {
    BASELINE: CONFIG["conditions"][BASELINE],
    "fixed_spectral": dict(COMMON, train_direction=False),
    "learn_strength_only": dict(COMMON, train_direction=False, learn_strength=True),
    "learn_direction_only": dict(COMMON),
    "learn_strength_and_direction": dict(COMMON, learn_strength=True),
    "learn_random_direction_only": dict(COMMON, basis="random"),
    "learn_both_from_identity": dict(COMMON, initial_strength=0.0, learn_strength=True),
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
CONFIG["paired_comparisons"] = [
    ("learn_strength_only", "fixed_spectral"),
    ("learn_direction_only", "fixed_spectral"),
    ("learn_strength_and_direction", "fixed_spectral"),
    ("learn_strength_and_direction", "learn_strength_only"),
    ("learn_strength_and_direction", "learn_direction_only"),
    ("learn_direction_only", "learn_random_direction_only"),
    ("learn_both_from_identity", "learn_strength_and_direction"),
]
CONFIG["validation_selection"] = [BASELINE, "learn_strength_and_direction"]
CONFIG["validation_selection_ungated"] = "learn_strength_and_direction"
CONFIG["reuse_experiments"] = ("exp_6_4", "exp_6")
