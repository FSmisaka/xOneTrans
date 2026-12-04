"""Let each backbone learn a bounded spectral strength from exact identity."""

from copy import deepcopy

from config.exp_6 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_4"
CONFIG["default_backbones"] = ("est", "onetrans")
baseline = "baseline_frozen_prefix"
CONFIG["conditions"] = {baseline: CONFIG["conditions"][baseline]}
CONFIG["validation_selection"] = [baseline]
CONFIG["paired_comparisons"] = []
for label, ratio in (("05", 0.05), ("10", 0.10)):
    spectral = f"adaptive_spectral_cap_{label}"
    random = f"adaptive_random_cap_{label}"
    for name, basis in ((spectral, "spectral"), (random, "random")):
        CONFIG["conditions"][name] = {
            "kind": "matched_gain", "basis": basis, "residual_ratio": ratio,
            "learn_strength": True,
        }
    CONFIG["validation_selection"].append(spectral)
    CONFIG["paired_comparisons"].append((spectral, random))
CONFIG["default_conditions"] = list(CONFIG["conditions"])
