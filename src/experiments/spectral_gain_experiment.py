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
from config.paths import CONFIG as PATHS
from src.experiments import continuous_spectral as spectral
from src.experiments.baseline_transfer import (
    LEARNED_ALPHA_MODELS, baseline_cache_signature, configure_transfer_batches,
    prepare_baseline, spectral_config, transfer_batch_profile,
)


def _selection(args):
    seeds = list(dict.fromkeys(args.seeds or CONFIG["seeds"]))
    models = list(dict.fromkeys(args.models or LEARNED_ALPHA_MODELS))
    checkpoints = {}
    if args.checkpoint_template:
        checkpoints = {
            (model, seed): Path(args.checkpoint_template.format(model=model, seed=seed)).expanduser().resolve()
            for model in models for seed in seeds
        }
        missing = [str(path) for path in checkpoints.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing pretrained checkpoints:\n" + "\n".join(missing))
    with spectral_config(CONFIG):
        specs = spectral.resolve_conditions(args.conditions)
    return models, seeds, checkpoints, specs


def run_gain_experiment(args):
    device, micro_batch, cuda_fast = transfer_batch_profile(args)
    models, seeds, checkpoints, specs = _selection(args)
    checkpoint_template = args.checkpoint_template

    runs_root = PATHS["results_root"] / "runs"
    suffix = "_debug" if args.debug else ""
    if cuda_fast:
        suffix += f"_cuda_mb{micro_batch}"
    for model in models:
        experiment = f"exp_6_{args.dataset}_{model}{suffix}"
        if not cuda_fast:
            experiment += f"_{device.type}"
        if checkpoint_template:
            experiment += f"_custom_{spectral._sha256(checkpoint_template)[:12]}"
        run_dir = runs_root / experiment
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = copy.deepcopy(CONFIG)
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
                        checkpoint = prepare_baseline(model, args.dataset, seed, args.debug, device,
                                                      reuse_path=reuse)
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


def dispatch_gain_experiment(args):
    """Keep one model/seed job on each GPU and refill a slot when it becomes free."""
    models, seeds, _, _ = _selection(args)
    jobs = deque((model, seed) for seed in seeds for model in models)
    command = [sys.executable, "-m", "src.experiments.run_experiment", "--exp", "6",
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
            for gpu, (model, seed, child) in list(active.items()):
                rc = child.poll()
                if rc is not None:
                    print(f"[gpu {gpu}] {model} seed={seed} exited {rc}", flush=True)
                    del active[gpu]
                    if rc:
                        failures.append(f"{model}/seed_{seed} (GPU {gpu}, exit {rc})")
            for gpu in args.gpus:
                if jobs and gpu not in active:
                    model, seed = jobs.popleft()
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
                    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                    env.setdefault("OMP_NUM_THREADS", "1")
                    env.setdefault("MKL_NUM_THREADS", "1")
                    print(f"[gpu {gpu}] starting {model} seed={seed}", flush=True)
                    child = subprocess.Popen(
                        [*command, "--models", model, "--seeds", str(seed)], env=env)
                    active[gpu] = (model, seed, child)
            if active:
                time.sleep(0.5)
    finally:
        for _, _, child in active.values():
            if child.poll() is None:
                child.terminate()
        for _, _, child in active.values():
            child.wait()
    if failures:
        raise SystemExit("exp6 jobs failed: " + ", ".join(failures))
