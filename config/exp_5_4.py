"""Learn three bounded gains and compare the spectral and random bases."""

from copy import deepcopy

from config.exp_5_2 import CONFIG as BASE


CONFIG = deepcopy(BASE)
CONFIG["experiment"] = "exp_5_4"
CONFIG["spectral"] = {
    "alpha_nodes": [1.0],
    "quadrature_weights": [1.0],
    "bracket_alpha_one": False,
    "band_residual": {"max_delta": 0.10, "random_seed": 37000},
}
CONFIG["conditions"] = {
    "baseline_frozen_prefix": dict(BASE["conditions"]["baseline_frozen_prefix"]),
    "spectral_band_residual": {"kind": "band_residual", "basis": "spectral"},
    "random_basis_band_residual": {"kind": "band_residual", "basis": "random"},
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
