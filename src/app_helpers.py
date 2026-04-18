import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DATA_DIR = PROJECT_ROOT / "data"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
DEFAULT_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with path.open() as f:
        return json.load(f)


def load_text(path, default=""):
    path = Path(path)
    if not path.exists():
        return default
    return path.read_text()


def load_csv(path):
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def class_names():
    dataset_summary = load_json(METRICS_DIR / "dataset_summary.json", default={})
    return dataset_summary.get("class_names", DEFAULT_CLASS_NAMES)


def model_comparison():
    return load_csv(METRICS_DIR / "model_comparison.csv")


def experiment_manifest():
    return load_json(METRICS_DIR / "experiment_manifest.json", default={})


def project_narrative():
    return load_json(METRICS_DIR / "project_narrative.json", default={})


def artifact_exists(relative_path):
    return (PROJECT_ROOT / relative_path).exists()


def plot_path(name):
    path = PLOTS_DIR / name
    return path if path.exists() else None


def available_plots():
    if not PLOTS_DIR.exists():
        return []
    return sorted(PLOTS_DIR.glob("*.png"))
