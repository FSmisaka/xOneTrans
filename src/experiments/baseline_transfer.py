"""Train a KuaiRand baseline, then run paired spectral interventions (Exp5)."""

import fcntl
import json
from contextlib import contextmanager
import copy
import math
import os

import torch
from torch.utils.data import DataLoader

from config.exp_4_3_continuous_representation import CONFIG as LOW_ALPHA
from config.exp_4_continuous_spectral import CONFIG as WIDE_ALPHA
from config.onetrans import CONFIG as MODEL
from config.paths import CONFIG as PATHS
from src.data.dataset import collate_batch
from src.experiments import continuous_spectral as spectral
from src.experiments.diagnostics import evaluate
from src.experiments.runner import resolve_device, train_model
from src.models.ranking_baselines import MODELS, RankingBaseline
from src.utils.logging import setup_logger
from src.utils.seed import set_seed

DEFAULTS = ["baseline_frozen_prefix", "global_learned_expert_mix", "continuous_representation_mix"]


def prepare_baseline(name, dataset, seed, debug, device):
    path = spectral._baseline_path(seed)
    metrics_path = path.with_name("metrics.json")
    cfg = spectral.EXP_4
    dataset_dir = PATHS["processed_dataset_dirs"][dataset]
    signature = spectral._sha256({
        "model": name, "model_config": MODEL, "dataset": dataset, "seed": seed,
        "debug": cfg["debug"] if debug else None, "micro_batch": cfg["training"]["max_micro_batch"],
        "inputs": {p.name: spectral._checkpoint_stat(p) for p in dataset_dir.iterdir()
                   if p.suffix in {".json", ".parquet"}},
    })
    if path.exists() and metrics_path.exists():
        try:
            cached = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            cached = {}
        if cached.get("signature") == signature:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"pretrain_{name}_{seed}", path.with_name("train.log"))
    set_seed(seed)
    bundle = spectral._setup_data(dataset, debug)
    model = RankingBaseline(name, bundle["data"].vocab_sizes(), MODEL).to(device)
    max_batch = cfg["training"]["max_micro_batch"]
    model, training = train_model(
        model, bundle["datasets"], seed, cfg["experiment"], logger, device,
        epochs=cfg["debug"]["epochs"] if debug else MODEL["epochs"],
        accum_steps=math.ceil(MODEL["batch_size"] / max_batch), eval_batch_size=max_batch)
    metrics = {}
    for split in ("valid", "test"):
        loader = DataLoader(bundle["datasets"][split], batch_size=max_batch,
                            collate_fn=collate_batch, num_workers=MODEL["num_workers"])
        result = evaluate(model, loader, device)
        metrics[split] = spectral._metric_dict(result["y_true"], result["y_pred"])
    torch.save({"model_state": model.state_dict()}, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    spectral._write_json(metrics_path, {"signature": signature, "model": name, "seed": seed, "dataset": dataset,
                                        "model_config": MODEL, "training": training, **metrics})


@contextmanager
def spectral_config(cfg):
    previous = spectral.EXP_4, spectral.EXP_ID, spectral.EXP4_ALPHAS
    spectral.EXP_4 = cfg
    spectral.EXP_ID = cfg["experiment"]
    spectral.EXP4_ALPHAS = cfg["spectral"]["alpha_nodes"]
    try:
        yield
    finally:
        spectral.EXP_4, spectral.EXP_ID, spectral.EXP4_ALPHAS = previous


def run_transfer(args):
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("Run one process per model. Select models with --models.")
    device = resolve_device(args.device)
    seeds = args.seeds or MODEL["seeds"]
    conditions = args.conditions or DEFAULTS
    for name in (args.models or MODELS):
        cfg = copy.deepcopy(LOW_ALPHA)
        if args.grid == "wide":
            cfg["spectral"].update(WIDE_ALPHA["spectral"])
            cfg["conditions"] = {**WIDE_ALPHA["conditions"], "continuous_representation_mix":
                                 LOW_ALPHA["conditions"]["continuous_representation_mix"]}
            cfg["spectral"]["continuous"].update(alpha_min=0.5, alpha_max=4.0)
        stage = f"exp_5_{args.dataset}_{name}" + ("_debug" if args.debug else "")
        experiment = f"{stage}_{args.grid}"
        cfg.update(experiment=experiment, summary_alias=f"summary_{experiment}")
        cfg["model"]["backbone"] = name
        cfg["training"]["max_micro_batch"] = 32
        cfg["evaluation"].update(max_batch_size=64, ner_batch_size=32)
        cfg["debug"].update(ner_batch_size=32)
        cfg["calibration"]["batch_size"] = 64
        cfg["baseline_checkpoint"] = str(PATHS["results_root"] / "runs" / stage /
                                         "baseline" / "seed_{seed}" / "checkpoint.pt")
        # Runs in the same model directory share checkpoints and summary files.
        stage_dir = PATHS["results_root"] / "runs" / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        with (stage_dir / ".run.lock").open("a") as lock, spectral_config(cfg):
            fcntl.flock(lock, fcntl.LOCK_EX)
            spectral.resolve_conditions(conditions)
            for seed in seeds:
                prepare_baseline(name, args.dataset, seed, args.debug, device)
            spectral.run_experiment_4(args.dataset, seeds, args.device, args.debug,
                                      args.skip_existing, conditions)
