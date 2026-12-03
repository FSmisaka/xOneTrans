"""Learn one spectral exponent per backbone or per impression."""

import copy
import math

from config.exp_4_2_low_alpha import CONFIG as BASE

CONFIG = copy.deepcopy(BASE)
CONFIG["experiment"] = "exp_5_2"
CONFIG["summary_alias"] = "summary_exp_5_2"
CONFIG["spectral"] = {
    "alpha_nodes": [1.0],
    "quadrature_weights": [1.0],
    "bracket_alpha_one": False,
    "learned_alpha": {"max_abs_log_alpha": math.log(8.0)},
}
CONFIG["conditions"] = {
    "baseline_frozen_prefix": {"kind": "single", "alpha": 1.0},
    "global_learned_alpha": {"kind": "global_learned_alpha"},
    "contextual_learned_alpha": {"kind": "contextual_learned_alpha"},
}
CONFIG["default_conditions"] = list(CONFIG["conditions"])
CONFIG["ablation_conditions"] = []
CONFIG["model"]["fusion_modes"] = []
CONFIG["evaluation"].update(compute_weight_stats=False, compute_node_metrics=False)
