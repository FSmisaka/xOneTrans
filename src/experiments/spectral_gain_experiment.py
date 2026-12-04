"""Run the same spectral-gain experiment on all five ranking backbones."""

import copy
import fcntl
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from config.exp_6 import CONFIG
from config.exp_6_1 import CONFIG as POSITIVE_CONTROL
from config.exp_6_2 import CONFIG as MATCHED_STRENGTH
from config.exp_6_3 import CONFIG as STRENGTH_SWEEP
from config.exp_6_4 import CONFIG as ADAPTIVE_STRENGTH
from config.exp_6_5 import CONFIG as STRENGTH_ABLATION
from config.exp_6_6 import CONFIG as DIRECTION_ABLATION
from config.paths import CONFIG as PATHS
from src.experiments import continuous_spectral as spectral
from src.experiments.baseline_transfer import (
    LEARNED_ALPHA_MODELS, baseline_cache_signature, configure_transfer_batches,
    prepare_baseline, spectral_config, transfer_batch_profile,
)


CONFIGS = {"6": CONFIG, "6_1": POSITIVE_CONTROL, "6_2": MATCHED_STRENGTH,
           "6_3": STRENGTH_SWEEP, "6_4": ADAPTIVE_STRENGTH, "6_5": STRENGTH_ABLATION,
           "6_6": DIRECTION_ABLATION}


def _selection(args, config):
    if config is not CONFIG and args.dataset != "1k":
        raise ValueError(f"{config['experiment']} uses the historical KuaiRand-1K split")
    seeds = list(dict.fromkeys(args.seeds or config["seeds"]))
    supported = config.get("backbones", LEARNED_ALPHA_MODELS)
    models = list(dict.fromkeys(args.models or config.get("default_backbones", supported)))
    if any(model not in supported for model in models):
        raise ValueError(f"{config['experiment']} supports {', '.join(supported)}")
    template = args.checkpoint_template or config.get("checkpoint_template")
    checkpoints = {}
    if template:
        checkpoints = {
            (model, seed): Path(template.format(model=model, seed=seed)).expanduser().resolve()
            for model in models for seed in seeds
        }
        missing = [str(path) for path in checkpoints.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing pretrained checkpoints. Use --checkpoint-template "
                                    "if the weights were relocated:\n" + "\n".join(missing))
    with spectral_config(config):
        specs = spectral.resolve_conditions(args.conditions)
    return models, seeds, checkpoints, specs


def run_gain_experiment(args, exp="6"):
    device, micro_batch, cuda_fast = transfer_batch_profile(args)
    base_config = CONFIGS[exp]
    models, seeds, checkpoints, specs = _selection(args, base_config)
    checkpoint_template = args.checkpoint_template

    runs_root = PATHS["results_root"] / "runs"
    suffix = "_debug" if args.debug else ""
    if cuda_fast:
        suffix += f"_cuda_mb{micro_batch}"
    for model in models:
        experiment = f"{base_config['experiment']}_{args.dataset}_{model}{suffix}"
        if not cuda_fast:
            experiment += f"_{device.type}"
        if checkpoint_template:
            experiment += f"_custom_{spectral._sha256(checkpoint_template)[:12]}"
        run_dir = runs_root / experiment
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = copy.deepcopy(base_config)
        cfg.update(experiment=experiment, summary_alias=f"summary_{experiment}")
        cfg["model"]["backbone"] = model
        configure_transfer_batches(cfg, micro_batch, cuda_fast)
        with spectral_config(cfg):
            for seed in seeds:
                with (run_dir / f".seed_{seed}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    checkpoint = checkpoints.get((model, seed))
                    if checkpoint is None:
                        cfg["baseline_checkpoint"] = str(
                            run_dir / "baseline" / "seed_{seed}" / "checkpoint.pt")
                        source = runs_root / f"exp_5_2_{args.dataset}_{model}{suffix}"
                        reuse = source / "baseline" / f"seed_{seed}" / "checkpoint.pt"
                        reuse_experiments = cfg.get("reuse_experiments", ())
                        if exp in ("6_2", "6_3", "6_4"):
                            reuse_experiments = ("exp_6",)
                        profile_suffix = suffix if cuda_fast else f"{suffix}_{device.type}"
                        earlier = [
                            runs_root / f"{name}_{args.dataset}_{model}{profile_suffix}"
                            / "baseline" / f"seed_{seed}" / "checkpoint.pt"
                            for name in reuse_experiments
                        ]
                        checkpoint = prepare_baseline(model, args.dataset, seed, args.debug, device,
                                                      reuse_path=reuse, reuse_paths=earlier)
                    cfg["baseline_checkpoint"] = str(checkpoint)
                    cfg["source_control"] = {
                        "backbone": model, "checkpoint": str(checkpoint),
                        "checkpoint_stat": spectral._checkpoint_stat(checkpoint),
                        "data_and_profile_signature": baseline_cache_signature(
                            model, args.dataset, seed, args.debug, cfg),
                    }
                    for condition, spec in specs:
                        spectral.run_condition_4(condition, spec, args.dataset, seed, str(device),
                                                 args.debug, args.skip_existing)
            with (run_dir / ".run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                spectral.summarize_exp_4()


def dispatch_gain_experiment(args, experiments=("6",)):
    """Keep one model/seed job on each GPU and refill a slot when it becomes free."""
    jobs = deque()
    for exp in experiments:
        models, seeds, _, _ = _selection(args, CONFIGS[exp])
        jobs.extend((exp, model, seed) for seed in seeds for model in models)
    command = [sys.executable, "-m", "src.experiments.run_experiment",
               "--dataset", args.dataset, "--device", "cuda", "--cuda-throughput"]
    if args.cuda_micro_batch is not None:
        command.extend(["--cuda-micro-batch", str(args.cuda_micro_batch)])
    if args.conditions:
        command.extend(["--conditions", *args.conditions])
    if args.checkpoint_template:
        command.extend(["--checkpoint-template", args.checkpoint_template])
    if args.skip_existing:
        command.append("--skip-existing")
    if args.debug:
        command.append("--debug")

    active = {}
    failures = []
    try:
        while jobs or active:
            for gpu, (exp, model, seed, child) in list(active.items()):
                rc = child.poll()
                if rc is not None:
                    print(f"[gpu {gpu}] exp {exp} {model} seed={seed} exited {rc}", flush=True)
                    del active[gpu]
                    if rc:
                        failures.append(f"exp {exp}/{model}/seed_{seed} (GPU {gpu}, exit {rc})")
            for gpu in args.gpus:
                if jobs and gpu not in active:
                    exp, model, seed = jobs.popleft()
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
                    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                    env.setdefault("OMP_NUM_THREADS", "1")
                    env.setdefault("MKL_NUM_THREADS", "1")
                    print(f"[gpu {gpu}] starting exp {exp} {model} seed={seed}", flush=True)
                    child = subprocess.Popen(
                        [*command, "--exp", exp, "--models", model, "--seeds", str(seed)], env=env)
                    active[gpu] = (exp, model, seed, child)
            if active:
                time.sleep(0.5)
    finally:
        for _, _, _, child in active.values():
            if child.poll() is None:
                child.terminate()
        for _, _, _, child in active.values():
            child.wait()
    if failures:
        raise SystemExit("exp6 jobs failed: " + ", ".join(failures))
