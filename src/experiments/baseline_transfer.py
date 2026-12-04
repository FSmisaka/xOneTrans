"""Train a KuaiRand baseline, then run paired spectral interventions."""

import copy
import fcntl
import json
import math
import os
from contextlib import contextmanager

import torch

from config.exp_4_3_continuous_representation import CONFIG as LOW_ALPHA
from config.exp_4_continuous_spectral import CONFIG as WIDE_ALPHA
from config.exp_5_2 import CONFIG as LEARNED_ALPHA
from config.onetrans import CONFIG as MODEL
from config.paths import CONFIG as PATHS
from src.data.dataset import make_sequence_loader
from src.experiments import continuous_spectral as spectral
from src.experiments.diagnostics import evaluate
from src.experiments.runner import resolve_device, train_model
from src.models.onetrans_diagnostic import OneTransDiagnostic
from src.models.ranking_baselines import MODELS, RankingBaseline
from src.utils.logging import setup_logger
from src.utils.seed import set_seed

DEFAULTS = ["baseline_frozen_prefix", "global_learned_expert_mix", "continuous_representation_mix"]
LEARNED_ALPHA_MODELS = ("onetrans", *MODELS)


def _matches_baseline(path, signature):
    if not path.is_file():
        return False
    try:
        metrics = json.loads(path.with_name("metrics.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return isinstance(metrics, dict) and metrics.get("signature") == signature


def baseline_cache_signature(name, dataset, seed, debug, cfg):
    dataset_dir = PATHS["processed_dataset_dirs"][dataset]
    model_cfg = {**MODEL, "use_residual_gate": False} if name == "onetrans" else MODEL
    return spectral._sha256({
        "model": name, "model_config": model_cfg, "dataset": dataset, "seed": seed,
        "debug": cfg["debug"] if debug else None, "micro_batch": cfg["training"]["max_micro_batch"],
        **({"cuda_throughput": True} if cfg["training"].get("cuda_throughput") else {}),
        "inputs": {p.name: spectral._checkpoint_stat(p) for p in dataset_dir.iterdir()
                   if p.suffix in {".json", ".parquet"}},
    })


def prepare_baseline(name, dataset, seed, debug, device, reuse_path=None, *, reuse_paths=()):
    path = spectral._baseline_path(seed)
    metrics_path = path.with_name("metrics.json")
    cfg = spectral.EXP_4
    cuda_fast = cfg["training"].get("cuda_throughput", False)
    max_batch = cfg["training"]["max_micro_batch"]
    eval_batch = cfg["evaluation"]["max_batch_size"] if cuda_fast else max_batch
    model_cfg = {**MODEL, "use_residual_gate": False} if name == "onetrans" else MODEL
    signature = baseline_cache_signature(name, dataset, seed, debug, cfg)
    if _matches_baseline(path, signature):
        return path
    for candidate in (*reuse_paths, reuse_path):
        if candidate is not None and _matches_baseline(candidate, signature):
            return candidate
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"pretrain_{name}_{seed}", path.with_name("train.log"))
    set_seed(seed)
    bundle = spectral._setup_data(dataset, debug)
    vocab = bundle["data"].vocab_sizes()
    model = (OneTransDiagnostic(vocab, model_cfg) if name == "onetrans"
             else RankingBaseline(name, vocab, model_cfg)).to(device)
    model, training = train_model(
        model, bundle["datasets"], seed, cfg["experiment"], logger, device,
        epochs=cfg["debug"]["epochs"] if debug else MODEL["epochs"],
        accum_steps=math.ceil(MODEL["batch_size"] / max_batch), eval_batch_size=eval_batch,
        cuda_fast=cuda_fast)
    metrics = {}
    for split in ("valid", "test"):
        loader = make_sequence_loader(bundle["datasets"][split], batch_size=eval_batch,
                                      cuda_fast=cuda_fast, num_workers=MODEL["num_workers"])
        result = evaluate(model, loader, device)
        metrics[split] = spectral._metric_dict(result["y_true"], result["y_pred"])
    torch.save({"model_state": model.state_dict()}, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    spectral._write_json(metrics_path, {"signature": signature, "model": name, "seed": seed,
                                        "dataset": dataset, "model_config": model_cfg,
                                        "training": training, **metrics})
    return path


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


def configure_transfer_batches(cfg, micro_batch, cuda_fast):
    cfg["training"]["max_micro_batch"] = micro_batch
    cfg["evaluation"].update(max_batch_size=64, ner_batch_size=32)
    cfg["debug"].update(ner_batch_size=32)
    cfg["calibration"]["batch_size"] = 64
    if cuda_fast:
        cfg["training"].update(cuda_throughput=True, accum_steps_multiplier=1)
        cfg["evaluation"].update(max_batch_size=micro_batch, ner_batch_size=micro_batch)
        cfg["debug"]["ner_batch_size"] = micro_batch
        cfg["calibration"]["batch_size"] = micro_batch


def transfer_batch_profile(args):
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("Run one process per model. Select models with --models.")
    device = resolve_device(args.device)
    cuda_fast = getattr(args, "cuda_throughput", False)
    micro_batch = 32
    if cuda_fast:
        if device.type != "cuda":
            raise ValueError("--cuda-throughput requires a CUDA device")
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("--cuda-throughput requires native CUDA BF16 support")
        micro_batch = args.cuda_micro_batch if args.cuda_micro_batch is not None else 512
        if micro_batch <= 0 or MODEL["batch_size"] % micro_batch:
            raise ValueError("--cuda-micro-batch must be a positive divisor of the effective batch size")
    return device, micro_batch, cuda_fast


def run_transfer(args, *, learned_alpha=False):
    device, micro_batch, cuda_fast = transfer_batch_profile(args)
    seeds = args.seeds or MODEL["seeds"]
    base_config = LEARNED_ALPHA if learned_alpha else LOW_ALPHA
    defaults = LEARNED_ALPHA["default_conditions"] if learned_alpha else DEFAULTS
    conditions = args.conditions or defaults
    models = LEARNED_ALPHA_MODELS if learned_alpha else MODELS
    grid = args.grid or "low"
    for name in (args.models or models):
        cfg = copy.deepcopy(base_config)
        if not learned_alpha and grid == "wide":
            cfg["spectral"].update(WIDE_ALPHA["spectral"])
            cfg["conditions"] = {**WIDE_ALPHA["conditions"], "continuous_representation_mix":
                                 LOW_ALPHA["conditions"]["continuous_representation_mix"]}
            cfg["spectral"]["continuous"].update(alpha_min=0.5, alpha_max=4.0)
        suffix = "_debug" if args.debug else ""
        stage = f"exp_5_{args.dataset}_{name}{suffix}"
        experiment = (f"exp_5_2_{args.dataset}_{name}{suffix}" if learned_alpha
                      else f"{stage}_{grid}")
        if cuda_fast:
            experiment += f"_cuda_mb{micro_batch}"
        cfg.update(experiment=experiment, summary_alias=f"summary_{experiment}")
        cfg["model"]["backbone"] = name
        configure_transfer_batches(cfg, micro_batch, cuda_fast)
        runs_root = PATHS["results_root"] / "runs"
        legacy_dir = runs_root / stage
        baseline_dir = runs_root / experiment if learned_alpha else legacy_dir
        checkpoint = baseline_dir / "baseline" / "seed_{seed}" / "checkpoint.pt"
        cfg["baseline_checkpoint"] = str(checkpoint)
        # Share the lock when the two experiments can use the same baseline files.
        lock_dir = baseline_dir if name == "onetrans" else legacy_dir
        lock_dir.mkdir(parents=True, exist_ok=True)
        with (lock_dir / ".run.lock").open("a") as lock, spectral_config(cfg):
            fcntl.flock(lock, fcntl.LOCK_EX)
            specs = spectral.resolve_conditions(conditions)
            if learned_alpha:
                for seed in seeds:
                    cfg["baseline_checkpoint"] = str(checkpoint)
                    reuse_path = legacy_dir / "baseline" / f"seed_{seed}" / "checkpoint.pt"
                    selected = prepare_baseline(name, args.dataset, seed, args.debug, device,
                                                reuse_path=reuse_path)
                    cfg["baseline_checkpoint"] = str(selected)
                    for condition, spec in specs:
                        spectral.run_condition_4(condition, spec, args.dataset, seed,
                                                 args.device, args.debug, args.skip_existing)
                spectral.summarize_exp_4()
            else:
                for seed in seeds:
                    prepare_baseline(name, args.dataset, seed, args.debug, device)
                spectral.run_experiment_4(args.dataset, seeds, args.device, args.debug,
                                          args.skip_existing, conditions)
