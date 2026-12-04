"""Learn a smooth activation-spectrum gain curve on each ranking backbone."""

from copy import deepcopy

from config.exp_5_3 import CONFIG as BASE, FIXED_ALPHA


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_6"
CONFIG["share_reference_basis"] = True
CONFIG["spectral"]["gain_curve"] = {"random_seed": 46000}
CONFIG["conditions"] = {
    "baseline_frozen_prefix": dict(BASE["conditions"]["baseline_frozen_prefix"]),
    "fixed_alpha_0.70710678": dict(BASE["conditions"]["fixed_alpha_0.70710678"]),
    "learned_spectral_gain": {"kind": "gain_curve", "basis": "spectral"},
    "warm_started_spectral_gain": {"kind": "gain_curve", "basis": "spectral",
                                   "init_alpha": FIXED_ALPHA},
    "learned_random_basis_gain": {"kind": "gain_curve", "basis": "random"},
    "learned_scale_only": {"kind": "gain_curve", "basis": "scale"},
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
