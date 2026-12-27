"""Training, inference, statistics and file handling for attention experiments."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


import numpy as np
import pandas as pd
import torch
from idasnet import evaluate as trainer
from idasnet.statistics import cluster_bootstrap_ci, berry_mean_predictions
from sklearn.model_selection import GroupShuffleSplit
from data.folds import load_raw_dataset
from idasnet.protocol import TRAINING, load_run_config

DEFAULT_VALIDATION_FRACTION = TRAINING["validation_fraction"]
DEFAULT_VALIDATION_SEED = 2026
DEFAULT_EPOCH_SELECTION_SEED = 72026
DEFAULT_BOOTSTRAP_SEED_BASE = 2026

METRICS = ["R2", "RMSE", "MAE"]


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, data):
    Path(path).write_text(
        json.dumps(_plain(data), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def validate_manifest(dataset, manifest, repeats):
    """Check sample identity, NH7 separation and exact once-per-repeat coverage."""
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if payload["n_samples"] != len(dataset.X):
        raise ValueError("Manifest sample count differs from the selected raw dataset")
    available = sorted({f["repeat"] for f in payload["folds"]})
    if repeats < 1 or repeats > len(available):
        raise ValueError(f"outer_repeats must be between 1 and {len(available)}")
    folds = [f for f in payload["folds"] if f["repeat"] in available[:repeats]]
    n = len(dataset.X)
    seen_pairs = set()
    for f in folds:
        pair = (f["repeat"], f["fold"])
        if pair in seen_pairs:
            raise ValueError("Duplicate repeat/fold in manifest")
        seen_pairs.add(pair)
        train, test = np.asarray(f["train_indices"]), np.asarray(f["test_indices"])
        if (
            train.ndim != 1
            or test.ndim != 1
            or len(train) == 0
            or len(test) == 0
            or len(np.unique(train)) != len(train)
            or len(np.unique(test)) != len(test)
            or np.any(train < 0)
            or np.any(test < 0)
            or np.any(train >= n)
            or np.any(test >= n)
            or set(train) & set(test)
            or set(train) | set(test) != set(range(n))
        ):
            raise ValueError("Invalid or overlapping outer train/test indices")
        for split, indices in [("train", train), ("test", test)]:
            if dataset.global_ids[indices].tolist() != f[f"{split}_sample_ids"]:
                raise ValueError("Manifest sample IDs/order do not match the raw dataset")
            groups = sorted(set(dataset.acquisition_ids[indices]))
            if groups != sorted(f[f"{split}_groups"]):
                raise ValueError("Manifest acquisition IDs do not match the raw dataset")
        if set(dataset.acquisition_ids[train]) & set(dataset.acquisition_ids[test]):
            raise ValueError("The outer training and test sets share an acquisition ID.")
    for repeat in available[:repeats]:
        coverage = np.zeros(n, dtype=int)
        for f in folds:
            if f["repeat"] == repeat:
                coverage[f["test_indices"]] += 1
        if not np.all(coverage == 1):
            raise ValueError("Every sample must be tested exactly once per outer repeat")
    return {**payload, "n_repeats": repeats, "folds": folds}


def make_validation_split(dataset, fold, fraction, split_seed, selection_seed):
    """Hold out whole training clusters to select the refit duration."""
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be strictly between zero and one")
    outer_train = np.asarray(fold["train_indices"], dtype=int)
    seed = split_seed + int(fold["repeat"]) * 10000 + int(fold["fold"]) * 1000
    groups = dataset.acquisition_ids[outer_train]
    if len(np.unique(groups)) < 2:
        raise ValueError("Need at least two outer-training NH7 groups for validation")
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    train_local, validation_local = next(splitter.split(np.zeros(len(outer_train)), groups=groups))
    train, validation = outer_train[train_local], outer_train[validation_local]
    test = np.asarray(fold["test_indices"], dtype=int)
    if not len(train) or not len(validation) or set(train) | set(validation) != set(outer_train):
        raise ValueError("Invalid training/validation coverage")
    for a, b in ((train, validation), (train, test), (validation, test)):
        if set(a) & set(b) or set(dataset.acquisition_ids[a]) & set(dataset.acquisition_ids[b]):
            raise ValueError("A sample or acquisition ID occurs in more than one training, validation or test subset.")
    return {
        "repeat": int(fold["repeat"]),
        "fold": int(fold["fold"]),
        "split_seed": seed,
        "epoch_selection_seed": selection_seed
        + int(fold["repeat"]) * 10000
        + int(fold["fold"]) * 1000,
        "validation_group_fraction_requested": fraction,
        "train_indices": train.tolist(),
        "validation_indices": validation.tolist(),
        "outer_test_indices": test.tolist(),
        "train_sample_ids": dataset.global_ids[train].tolist(),
        "validation_sample_ids": dataset.global_ids[validation].tolist(),
        "train_groups": sorted(set(dataset.acquisition_ids[train].tolist())),
        "validation_groups": sorted(set(dataset.acquisition_ids[validation].tolist())),
        "outer_test_groups": sorted(set(dataset.acquisition_ids[test].tolist())),
    }


def validate_parameter_source(dataset, config, manifest):
    """Check that each parameter record belongs to its outer training fold."""
    source = Path(config.reference_result)
    source_config_path = source / "run_config.json"
    source_manifest_path = source / "outer_folds.json"
    reference_config = load_run_config(source_config_path, trainer.RunConfig)
    if reference_config.get("model_type") != "IDASNet":
        raise ValueError("Expected a full-input IDASNet run.")
    if list(reference_config["train_seeds"]) != list(config.train_seeds):
        raise ValueError("Training seeds differ from the reference IDASNet run")
    if reference_config.get("target") != config.target:
        raise ValueError("Hyperparameter source predicts another target")
    if int(reference_config["batch_size"]) != config.batch_size:
        raise ValueError("Batch size differs from the reused IDASNet training recipe")
    source_dataset = load_raw_dataset(source / "dataset_snapshot.pt")
    if not same_dataset(dataset, source_dataset):
        raise ValueError("Reference dataset differs from current samples, features or targets")
    source_folds = validate_manifest(source_dataset, source_manifest_path, config.outer_repeats)
    by_pair = {(f["repeat"], f["fold"]): f for f in source_folds["folds"]}
    parameters = []
    required = {
        "learning_rate",
        "weight_decay",
        "dropout",
        "stem_channels",
        "feature_channels",
        "deep_channels",
        "hidden_dim",
        "raw_channel_reduction",
        "wavelength_reduction",
        "feature_channel_reduction",
        "optimizer",
        "use_scheduler",
    }
    for fold in manifest["folds"]:
        pair = (fold["repeat"], fold["fold"])
        if pair not in by_pair:
            raise ValueError(f"Missing source outer fold: {pair}")
        for key in (
            "seed",
            "train_indices",
            "test_indices",
            "train_sample_ids",
            "test_sample_ids",
            "train_groups",
            "test_groups",
        ):
            if fold[key] != by_pair[pair][key]:
                raise ValueError(f"Source outer fold mismatch at {pair}: {key}")
        relative = f"repeat_{pair[0] + 1:02d}/fold_{pair[1] + 1:02d}/inner_best.json"
        path = source / relative
        item = json.loads(path.read_text(encoding="utf-8"))
        params = item["best_params"]
        if not required.issubset(params):
            raise ValueError(f"Incomplete source hyperparameters: {path}")
        if any(
            (not np.isfinite(float(params[k])) for k in required - {"optimizer", "use_scheduler"})
        ):
            raise ValueError("Non-finite source hyperparameter")
        parameters.append(
            {
                "repeat": pair[0],
                "fold": pair[1],
                "params": params,
                "source_file": str(path),
                "source_best_trial": item["best_trial_number"],
            }
        )
    return parameters


def evaluation_metrics(model, loader, target, device):
    """Calculate all learning-curve metrics from one inference pass."""
    prediction = trainer.predict(model, loader, device)
    y, z = target.numpy().astype(float), prediction.astype(float)
    mse = float(np.mean((z - y) ** 2))
    if not np.isfinite(mse):
        raise FloatingPointError("Non-finite evaluation loss")
    return {"MSE": mse, **trainer.compute_metrics(y, z), "bias": float(np.mean(z - y))}


def refit_plan(dataset, config, manifest):
    """Use each outer fold's full-input parameters and a grouped epoch-selection split."""
    parameters = validate_parameter_source(dataset, config, manifest)
    assignments = [
        make_validation_split(
            dataset, fold, config.validation_fraction, config.validation_seed,
            config.epoch_selection_seed,
        )
        for fold in manifest["folds"]
    ]
    return parameters, assignments


def save_dataset_metadata(root, dataset):
    save_json(root / "dataset_metadata.json", {
        "input_shape": list(dataset.X.shape), "sample_ids": dataset.global_ids,
        "acquisition_ids": dataset.acquisition_ids, "dates": dataset.dates,
        "processing_methods": dataset.processing_methods, "wavelengths_nm": dataset.wavelengths,
    })


def normalized_inputs(dataset, train, other):
    """Normalize each requested spectrum independently; return the two subsets."""
    tx = trainer.normalize_spectra(dataset.X[torch.as_tensor(train, dtype=torch.long)])
    vx = trainer.normalize_spectra(dataset.X[torch.as_tensor(other, dtype=torch.long)])
    return (tx, vx)


def new_model(params, dataset, config, experiment):
    from experiments.models import build_ablation_model

    return build_ablation_model(params, dataset.X.shape[1], dataset.X.shape[2], experiment)


def seed_training_stream(seed):
    # Start a reproducible training/dropout stream after network construction.
    trainer.set_seed(seed)


def train_epoch(model, loader, optimizer, device):
    model.train()
    squared_error = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device).reshape(-1)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x)["pred"].reshape(-1), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        squared_error += float(loss.detach().cpu()) * len(y)
        n += len(y)
    return squared_error / n


def collect_inference(model, x, y, indices, dataset, config, device):
    """Collect predictions and attention weights required by the experiments."""
    model.eval()
    parts = {}
    with torch.inference_mode():
        for start in range(0, len(x), config.batch_size):
            result = model(x[start : start + config.batch_size].to(device))
            for key, value in result.items():
                parts.setdefault(key, []).append(value.cpu().numpy())
    arrays = {key: np.concatenate(values) for key, values in parts.items()}
    arrays.update(
        sample_indices=np.asarray(indices, dtype=int),
        sample_ids=dataset.global_ids[indices],
        acquisition_ids=dataset.acquisition_ids[indices],
        measured_TSS=y.numpy(),
    )
    return arrays


def bootstrap_ci(ensemble, iterations, seed):
    return cluster_bootstrap_ci(ensemble, iterations, seed)


def diagnostic_tables(ensemble, directory):
    data = ensemble.copy()
    data["residual_predicted_minus_measured"] = data.ensemble_predicted_TSS - data.measured_TSS
    data["bland_altman_average"] = (data.ensemble_predicted_TSS + data.measured_TSS) / 2
    data["year"] = data.sample_id.str[:4]
    data.to_csv(directory / "diagnostic_data_by_repeat.csv", index=False)
    diagnostics, ranges, years = [], [], []
    low, high = np.quantile(data.drop_duplicates("sample_id").measured_TSS, [1 / 3, 2 / 3])
    for repeat, block in data.groupby("repeat"):
        error = block.residual_predicted_minus_measured
        slope, intercept = trainer._linear_fit(block.measured_TSS, block.ensemble_predicted_TSS)
        cs, ci = trainer._linear_fit(block.ensemble_predicted_TSS, block.measured_TSS)
        diagnostics.append(
            {
                "repeat": repeat,
                "bias": error.mean(),
                "error_sd": error.std(ddof=1),
                "lower_loa": error.mean() - 1.96 * error.std(ddof=1),
                "upper_loa": error.mean() + 1.96 * error.std(ddof=1),
                "prediction_on_measurement_slope": slope,
                "prediction_on_measurement_intercept": intercept,
                "calibration_measured_on_prediction_slope": cs,
                "calibration_measured_on_prediction_intercept": ci,
            }
        )
        for label, mask in [
            ("low", block.measured_TSS <= low),
            ("middle", (block.measured_TSS > low) & (block.measured_TSS <= high)),
            ("high", block.measured_TSS > high),
        ]:
            part = block[mask]
            if len(part):
                ranges.append(
                    {
                        "repeat": repeat,
                        "TSS_range": label,
                        "n": len(part),
                        "low_boundary": low,
                        "high_boundary": high,
                        "bias": part.residual_predicted_minus_measured.mean(),
                        **trainer.compute_metrics(part.measured_TSS, part.ensemble_predicted_TSS),
                    }
                )
        for year, part in block.groupby("year"):
            years.append(
                {
                    "repeat": repeat,
                    "year": year,
                    "n": len(part),
                    **trainer.compute_metrics(part.measured_TSS, part.ensemble_predicted_TSS),
                }
            )
    pd.DataFrame(diagnostics).to_csv(directory / "diagnostics_by_repeat.csv", index=False)
    pd.DataFrame(ranges).to_csv(directory / "metrics_by_TSS_range_and_repeat.csv", index=False)
    pd.DataFrame(years).to_csv(directory / "metrics_by_year_and_repeat.csv", index=False)
    averaged = berry_mean_predictions(ensemble)
    averaged["residual_predicted_minus_measured"] = averaged.ensemble_predicted_TSS - averaged.measured_TSS
    averaged["bland_altman_average"] = (averaged.ensemble_predicted_TSS + averaged.measured_TSS) / 2
    averaged.to_csv(directory / "berry_mean_predictions.csv", index=False)
    return averaged


def save_method_rank_data(attention, directory):
    """Keep tied attention scores tied when exporting method ranks."""
    ranked_rows, stability = [], []
    for split, part in attention.groupby("split"):
        wide = part.pivot(index=["repeat", "fold", "train_seed"], columns="index", values="mean")
        average_ranks = wide.rank(axis=1, ascending=False, method="average")
        minimum_ranks = wide.rank(axis=1, ascending=False, method="min")
        maximum_ranks = wide.rank(axis=1, ascending=False, method="max")
        for index in wide.columns:
            frequency = np.zeros(wide.shape[1])
            for lo, hi in zip(minimum_ranks[index], maximum_ranks[index]):
                frequency[int(lo) - 1 : int(hi)] += 1 / (hi - lo + 1)
            for position, value in enumerate(frequency / len(wide), start=1):
                ranked_rows.append(
                    {
                        "split": split,
                        "method_index": index,
                        "rank": position,
                        "frequency": value,
                        "tie_policy": "equal mass across tied positions",
                    }
                )
        for (repeat, fold), group in average_ranks.groupby(level=["repeat", "fold"]):
            ranks = group.to_numpy()
            values = [
                float(np.corrcoef(ranks[i], ranks[j])[0, 1])
                for i in range(len(ranks))
                for j in range(i + 1, len(ranks))
                if ranks[i].std() > 0 and ranks[j].std() > 0
            ]
            stability.append(
                {
                    "split": split,
                    "repeat": repeat,
                    "fold": fold,
                    "mean_pairwise_spearman": float(np.mean(values)) if values else np.nan,
                    "valid_seed_pairs": len(values),
                    "total_seed_pairs": len(ranks) * (len(ranks) - 1) // 2,
                }
            )
    pd.DataFrame(ranked_rows).to_csv(directory / "method_rank_frequencies.csv", index=False)
    pd.DataFrame(stability).to_csv(directory / "method_rank_stability_by_fold.csv", index=False)


def same_dataset(first, second):
    return (torch.equal(first.X, second.X) and torch.equal(first.y, second.y)
            and first.processing_methods == second.processing_methods
            and first.wavelengths == second.wavelengths
            and all(np.array_equal(getattr(first, name), getattr(second, name))
                    for name in ("global_ids", "acquisition_ids", "dates")))
