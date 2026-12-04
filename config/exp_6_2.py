"""Compare real and random EST spectra at the same activation perturbation."""

from copy import deepcopy

from config.exp_6 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_2"
CONFIG["backbones"] = ("est",)
CONFIG["conditions"] = {"baseline_frozen_prefix": CONFIG["conditions"]["baseline_frozen_prefix"]}
CONFIG["paired_comparisons"] = []
for label, ratio in (("05", 0.05), ("10", 0.10)):
    spectral = f"spectral_rms_{label}"
    CONFIG["conditions"][spectral] = {"kind": "matched_gain", "basis": "spectral",
                                      "residual_ratio": ratio}
    for replicate, seed in enumerate((46000, 47000), start=1):
        random = f"random_rms_{label}_rotation_{replicate}"
        CONFIG["conditions"][random] = {"kind": "matched_gain", "basis": "random",
                                       "residual_ratio": ratio, "random_seed": seed}
        CONFIG["paired_comparisons"].append((spectral, random))
CONFIG["default_conditions"] = list(CONFIG["conditions"])
