"""Training defaults, search spaces and saved run settings."""
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
from idasnet.statistics import BOOTSTRAP_ITERATIONS, BOOTSTRAP_SEED

STUDY_TITLE = (
    'IDASNet: Preprocessing-Channel and Wavelength Attention for Hyperspectral '
    'Estimation of Total Soluble Solids in Grape Berries'
)
PROTOCOL_VERSION = '1.0'
TRAINING = {
    'outer_splits': 5,
    'outer_repeats': 5,
    'outer_base_seed': 2026,
    'inner_splits': 4,
    'n_trials': 30,
    'max_epochs': 500,
    'patience': 50,
    'batch_size': 8,
    'train_seeds': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    'validation_fraction': 0.2,
    'bootstrap_iterations': BOOTSTRAP_ITERATIONS,
    'bootstrap_seed': BOOTSTRAP_SEED,
}


def load_run_config(path, config_type):
    """Check saved settings against the experiment configuration."""
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(config_type)}
    if set(settings) != expected:
        keys = ", ".join(sorted(set(settings) ^ expected))
        raise ValueError(f"{path} does not match {config_type.__name__}. Check fields: {keys}")
    if "target" in settings and settings["target"] != "TSS":
        raise ValueError("Expected a TSS prediction run.")
    return settings


def suggest(trial, model_type="IDASNet"):
    if model_type == "IDASNet":
        from idasnet.model import SEARCH_SPACE
    else:
        from baselines.neural_models import SEARCH_SPACE
    values = {
        name: (trial.suggest_float(name, **options) if isinstance(options, dict)
               else trial.suggest_categorical(name, options))
        for name, options in SEARCH_SPACE.items()
    }
    if model_type != "IDASNet":
        values["model_type"] = model_type
    return values


def protocol_settings():
    """Collect a detached settings snapshot for saved runs and resume checks."""
    from data import NORMALIZATION
    from data.build import PREPROCESSING
    from idasnet.model import SEARCH_SPACE as idasnet_space
    from baselines.neural_models import SEARCH_SPACE as neural_space
    from baselines.plsr import DEFAULT_SEARCH_SPACE as plsr_space
    from baselines.rf import DEFAULT_SEARCH_SPACE as rf_space
    from baselines.svr import DEFAULT_SEARCH_SPACE as svr_space
    from experiments.joint_inputs import DEFAULT_METHOD_TOPKS, DEFAULT_WAVELENGTH_TOPKS

    return deepcopy({
        "title": STUDY_TITLE,
        "protocol_version": PROTOCOL_VERSION,
        "training": TRAINING,
        "input_combinations": {
            "method_counts": DEFAULT_METHOD_TOPKS,
            "wavelength_counts": DEFAULT_WAVELENGTH_TOPKS,
        },
        "normalization": NORMALIZATION,
        "preprocessing": PREPROCESSING,
        "IDASNet": idasnet_space,
        "neural_baselines": neural_space,
        "PLSR": plsr_space,
        "SVR": svr_space,
        "RF": rf_space,
    })
