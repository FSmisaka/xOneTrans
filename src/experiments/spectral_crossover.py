"""Cross the two historical OneTrans starting checkpoints and fine-tuning profiles."""

import copy
import json
import os
from pathlib import Path

import torch

from config.exp_4_2_low_alpha import CONFIG as OLD_PROFILE
from config.exp_5_3 import CONFIG as NEW_PROFILE
from config.paths import CONFIG as PATHS
from src.experiments import continuous_spectral as spectral
from src.experiments.baseline_transfer import configure_transfer_batches, spectral_config
from src.experiments.runner import dist_rank, resolve_device

ARMS = ("old_on_5_3", "new_on_4_2")
CONTROL = "baseline_frozen_prefix"
FIXED = "fixed_alpha_0.70710678"


def _checkpoint(arm, seed, args):
    if arm == "old_on_5_3":
        template = args.old_checkpoint or OLD_PROFILE["baseline_checkpoint"]
    elif args.new_checkpoint:
        template = args.new_checkpoint
    else:
        source = PATHS["results_root"] / "runs" / "exp_5_2_1k_onetrans_cuda_mb512"
        record = source / CONTROL / f"seed_{seed}" / "config.yaml"
        if record.is_file():
            template = json.loads(record.read_text())["baseline_checkpoint"]
        else:
            template = str(source / "baseline" / "seed_{seed}" / "checkpoint.pt")
    return Path(template.format(seed=seed)).expanduser().resolve()


def _profile(arm):
    if arm == "old_on_5_3":
        cfg = copy.deepcopy(NEW_PROFILE)
        cfg["model"]["backbone"] = "onetrans"
        configure_transfer_batches(cfg, 512, cuda_fast=True)
    else:
        cfg = copy.deepcopy(OLD_PROFILE)
    return cfg


def run_crossover(args):
    if args.dataset != "1k":
        raise ValueError("The historical OneTrans crossover uses KuaiRand-1K")
    arms = [args.arm] if args.arm else ARMS
    seeds = args.seeds or OLD_PROFILE["seeds"]
    checkpoints = {(arm, seed): _checkpoint(arm, seed, args) for arm in arms for seed in seeds}
    missing = [f"{arm}, seed {seed}: {path}" for (arm, seed), path in checkpoints.items()
               if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing pretrained OneTrans weights (set --old-checkpoint or "
                                "--new-checkpoint if relocated):\n" + "\n".join(missing))
    for arm in arms:
        if len({checkpoints[arm, seed] for seed in seeds}) != len(set(seeds)):
            raise ValueError(f"{arm} needs distinct pretrained checkpoints for distinct seeds")
    if len(arms) == 2 and any(checkpoints[ARMS[0], s] == checkpoints[ARMS[1], s] for s in seeds):
        raise ValueError("Old and new checkpoints must differ")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = resolve_device(args.device)
    if "old_on_5_3" in arms:
        if world_size != 1 or device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("The exp_5_3 profile requires single-process CUDA with native BF16")
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("The exp_5_3 profile requires native CUDA BF16")

    for arm in arms:
        cfg = _profile(arm)
        experiment = f"exp_5_5_1k_{arm}"
        if arm == "new_on_4_2":
            experiment += f"_{device.type}_ws{world_size}"
        if args.debug:
            experiment += "_debug"
        cfg.update(experiment=experiment, summary_alias=f"summary_{experiment}")
        for seed in seeds:
            checkpoint = checkpoints[arm, seed]
            cfg.update(baseline_checkpoint=str(checkpoint), source_control={
                "arm": arm, "checkpoint": str(checkpoint),
                "checkpoint_stat": spectral._checkpoint_stat(checkpoint),
                "device_type": device.type, "world_size": world_size,
            })
            with spectral_config(cfg):
                basis_path = (PATHS["results_root"] / "runs" / experiment / CONTROL
                              / f"seed_{seed}" / "spectral_basis.pt")
                identity, fixed = spectral.resolve_conditions([CONTROL, FIXED])
                spectral.run_condition_4(*identity, args.dataset, seed, args.device, args.debug,
                                         args.skip_existing and basis_path.is_file())
                basis = None
                if dist_rank() == 0:
                    basis = torch.load(basis_path, map_location="cpu", weights_only=True)
                if world_size > 1:
                    shared = [basis]
                    torch.distributed.broadcast_object_list(shared, src=0)
                    basis = shared[0]
                spectral.run_condition_4(*fixed, args.dataset, seed, args.device, args.debug,
                                         args.skip_existing, basis)
        if dist_rank() == 0:
            with spectral_config(cfg):
                spectral.summarize_exp_4()
