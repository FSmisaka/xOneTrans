"""Compare fixed, learned spectral and learned random directions at equal RMS."""

from copy import deepcopy

from config.exp_6 import CONFIG as BASE
from config.exp_6_5 import CONFIG as ABLATION


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_6"
CONFIG["conditions"] = {
    name: deepcopy(ABLATION["conditions"][name])
    for name in ("baseline_frozen_prefix", "fixed_spectral",
                 "learn_direction_only", "learn_random_direction_only")
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
CONFIG["paired_comparisons"] = [
    ("learn_direction_only", "fixed_spectral"),
    ("learn_direction_only", "learn_random_direction_only"),
    ("fixed_spectral", "learn_random_direction_only"),
]
CONFIG["reuse_experiments"] = ("exp_6_5", "exp_6_4", "exp_6")
