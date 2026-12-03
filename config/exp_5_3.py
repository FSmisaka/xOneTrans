"""Separate the scale and shape effects of the legacy alpha transform."""

from copy import deepcopy

from config.exp_5_2 import CONFIG as BASE


FIXED_ALPHA = 0.70710678
CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_5_3"
CONFIG["spectral"] = {
    "alpha_nodes": [FIXED_ALPHA, 1.0],
    "quadrature_weights": [0.5, 0.5],
    "bracket_alpha_one": False,
}
CONFIG["conditions"] = {
    "baseline_frozen_prefix": dict(BASE["conditions"]["baseline_frozen_prefix"]),
    "fixed_alpha_0.70710678": {"kind": "single", "alpha": FIXED_ALPHA, "report_rms": True},
    "matched_rms_scale": {"kind": "matched_rms_scale", "alpha": FIXED_ALPHA, "report_rms": True},
    "preserved_rms_spectrum": {"kind": "preserved_rms_spectrum", "alpha": FIXED_ALPHA,
                               "report_rms": True},
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
