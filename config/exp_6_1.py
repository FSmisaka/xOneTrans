"""Use the historical positive-control OneTrans checkpoint in the exp6 workflow."""

from copy import deepcopy

from config.exp_4_2_low_alpha import CONFIG as OLD
from config.exp_6 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6_1"
CONFIG["backbones"] = ("onetrans",)
CONFIG["checkpoint_template"] = OLD["baseline_checkpoint"]
CONFIG["conditions"] = {
    name: CONFIG["conditions"][name]
    for name in ("baseline_frozen_prefix", "fixed_alpha_0.70710678",
                 "learned_spectral_gain", "warm_started_spectral_gain")
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
