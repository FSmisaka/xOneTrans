"""Run paired ablations starting from a completed exp_5_2 identity control."""

import copy
import fcntl
import json
import os
from pathlib import Path

import torch

from config.exp_5_2 import CONFIG as SOURCE_CONFIG
from config.exp_5_3 import CONFIG as RMS_CONFIG
from config.exp_5_4 import CONFIG as BAND_CONFIG
from config.onetrans import CONFIG as MODEL
from config.paths import CONFIG as PATHS
from src.experiments import continuous_spectral as spectral
from src.experiments.baseline_transfer import baseline_cache_signature, spectral_config
from src.experiments.runner import resolve_device
from src.models.spectral_transform import build_spectral_transform


CONTROL = "baseline_frozen_prefix"
CONFIGS = {"5_3": RMS_CONFIG, "5_4": BAND_CONFIG}
MODELS = {"5_3": ("onetrans",), "5_4": ("onetrans", "mixformer")}


def _load_source(experiment, dataset, model, seed, debug, device):
    source_dir = PATHS["results_root"] / "runs" / experiment / CONTROL / f"seed_{seed}"
    if not (source_dir / "metrics_test.json").is_file():
        raise FileNotFoundError(
            f"A completed exp_5_2 alpha=1 control is required: {source_dir}. "
            "Use the same dataset, models, seeds, debug and CUDA profile as the source run.")
    original = json.loads((source_dir / "config.yaml").read_text())
    control = json.loads((source_dir / "metrics_combined.json").read_text())
    source_checkpoint = Path(original["baseline_checkpoint"])
    spec = SOURCE_CONFIG["conditions"][CONTROL]
    expected = {"experiment": experiment, "dataset": dataset, "seed": seed, "debug": debug,
                "condition": CONTROL, "condition_spec": spec,
                "model_cfg": {**MODEL, "backbone": model, "use_residual_gate": False}}
    if any(original[key] != value for key, value in expected.items()):
        raise ValueError(f"exp_5_2 control metadata does not match this run: {source_dir}")
    if not source_checkpoint.is_file() or (
            spectral._checkpoint_stat(source_checkpoint) != original["baseline_checkpoint_stat"]):
        raise ValueError(f"Original exp_5_2 pretraining checkpoint is missing or changed: {source_checkpoint}")
    source_device = control["model_summary"]["device"]
    if torch.device(source_device).type != device.type:
        raise ValueError(f"Source control ran on {source_device}. Select the same device type.")

    source_cfg = copy.deepcopy(SOURCE_CONFIG)
    source_cfg.update({key: original[key] for key in
                       ("experiment", "calibration", "spectral", "training", "evaluation")})
    source_cfg["debug"]["ner_batch_size"] = original["evaluation"]["ner_batch_size"]
    source_signature = original["run_signature"]
    with spectral_config(source_cfg):
        expected_signature = spectral._run_signature(seed, CONTROL, spec, dataset, source_checkpoint, debug)
    pretraining = json.loads(source_checkpoint.with_name("metrics.json").read_text())
    if pretraining.get("signature") != baseline_cache_signature(model, dataset, seed, debug, source_cfg):
        raise ValueError(f"exp_5_2 pretraining data or configuration changed: {source_checkpoint}")

    basis_path = source_dir / "spectral_basis.pt"
    basis = torch.load(basis_path, map_location="cpu", weights_only=True)
    completed = json.loads((source_dir / "metrics_test.json").read_text())
    if any(signature != source_signature for signature in
           (expected_signature, control["run_signature"], completed["run_signature"],
            basis["metadata"]["run_signature"])):
        raise ValueError(f"exp_5_2 control, calibration or checkpoint provenance differs: {source_dir}")
    if basis["metadata"]["calibration_split"] != "train":
        raise ValueError(f"Expected a train-fitted reference spectrum: {source_dir}")

    provenance = {"experiment": experiment, "run_signature": source_signature,
                  "basis_file": str(basis_path), "basis_stat": spectral._checkpoint_stat(basis_path)}
    return source_cfg, source_checkpoint, control, basis, provenance


def _adapt_reference(source, cfg):
    basis = source["basis"]
    nodes = cfg["spectral"]["alpha_nodes"]
    old_calibration = dict(zip(source["alpha_nodes"], source["calibration_ner"]))
    transforms = [build_spectral_transform(
        basis["sigma"], basis["V"], alpha,
        rank_relative_tolerance=cfg["calibration"]["rank_relative_tolerance"]) for alpha in nodes]
    return {**source, "alpha_nodes": nodes,
            "quadrature_weights": cfg["spectral"]["quadrature_weights"],
            "transforms": transforms, "reference_ner": [value["analytic_ner"] for value in transforms],
            # Empirical calibration NER is available only for nodes in the original run.
            "calibration_ner": [old_calibration.get(alpha) for alpha in nodes]}


def run_followup(args):
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("Run one process per backbone and select it with --models.")
    models = args.models or MODELS[args.exp]
    if any(model not in MODELS[args.exp] for model in models):
        raise ValueError(f"exp_{args.exp} supports {', '.join(MODELS[args.exp])}")
    device = resolve_device(args.device)
    base_cfg = CONFIGS[args.exp]
    seeds = args.seeds or MODEL["seeds"]
    suffix = "_debug" if args.debug else ""
    if args.cuda_throughput:
        suffix += f"_cuda_mb{args.cuda_micro_batch if args.cuda_micro_batch is not None else 512}"
    for model in models:
        experiment = f"exp_{args.exp}_{args.dataset}_{model}{suffix}"
        source_id = f"exp_5_2_{args.dataset}_{model}{suffix}"
        experiment_dir = PATHS["results_root"] / "runs" / experiment
        experiment_dir.mkdir(parents=True, exist_ok=True)
        with (experiment_dir / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with spectral_config(base_cfg):
                specs = spectral.resolve_conditions(args.conditions)
            # Validate all original seeds before starting any new training.
            sources = [_load_source(source_id, args.dataset, model, seed, args.debug, device) for seed in seeds]
            for seed, (source_cfg, checkpoint, control, basis, provenance) in zip(seeds, sources):
                cfg = copy.deepcopy(base_cfg)
                cfg.update(experiment=experiment, summary_alias=f"summary_{experiment}",
                           baseline_checkpoint=str(checkpoint), source_control=provenance)
                cfg["model"]["backbone"] = model
                cfg.update({key: source_cfg[key] for key in ("training", "evaluation", "calibration", "debug")})
                reference = _adapt_reference(basis, cfg)
                borrowed = {**control, "experiment": experiment, "source_control": provenance,
                            "spectral_alpha_nodes": reference["alpha_nodes"],
                            "reference_ner": reference["reference_ner"],
                            "calibration_ner": reference["calibration_ner"],
                            "transform_stats": {"calibration_rms_ratio": 1.0}}
                metrics_dir = PATHS["metrics_root"] / experiment
                spectral._write_json(metrics_dir / f"{CONTROL}__{seed}.json", borrowed)
                spectral._write_json(experiment_dir / CONTROL / f"seed_{seed}" / "reused_control.json", borrowed)
                print(f"[reuse] {source_id}/{CONTROL}/seed_{seed}")
                with spectral_config(cfg):
                    for condition, spec in specs:
                        if condition != CONTROL:
                            spectral.run_condition_4(condition, spec, args.dataset, seed, str(device),
                                                     args.debug, args.skip_existing, reference)
            with spectral_config(cfg):
                spectral.summarize_exp_4()
