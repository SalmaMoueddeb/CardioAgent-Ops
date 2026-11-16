"""Train and validate the decision-tree PCG classifier.

The split is grouped by patient identifier (the part before the first "_")
to prevent recordings from the same patient leaking into both partitions.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from features import compute_fixed_frames, extract_mel_feature

LABELS = ("normal", "abnormal")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-decision-tree"


def patient_id(path: Path) -> str:
    return path.stem.split("_", 1)[0]


def load_dataset(dataset_dir: Path, fixed_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    for label_index, label in enumerate(LABELS):
        for path in sorted(dataset_dir.joinpath(label).glob("*.wav")):
            try:
                vector, _ = extract_mel_feature(path, fixed_frames)
            except Exception as exc:
                print(f"Fichier ignore {path}: {exc}")
                continue
            features.append(vector)
            labels.append(label_index)
            groups.append(patient_id(path))

    if not features or len(set(labels)) != len(LABELS):
        raise ValueError("Le dataset doit contenir des fichiers lisibles dans normal et abnormal.")
    return np.asarray(features), np.asarray(labels), np.asarray(groups)


class Tracker:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def setup(self) -> None:
        if not self.enabled:
            return
        try:
            urllib.request.urlopen(f"{MLFLOW_TRACKING_URI}/health", timeout=5)
        except Exception as exc:
            raise SystemExit(
                f"MLflow injoignable sur {MLFLOW_TRACKING_URI} ({exc}). "
                "Demarrez mlflow-server ou utilisez --no-mlflow."
            )
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    def run(self, name: str, nested: bool = False):
        return mlflow.start_run(run_name=name, nested=nested) if self.enabled else nullcontext()

    def params(self, values: dict) -> None:
        if self.enabled:
            mlflow.log_params(values)

    def metrics(self, values: dict) -> None:
        if self.enabled:
            mlflow.log_metrics({key: float(value) for key, value in values.items()})

    def tags(self, values: dict) -> None:
        if self.enabled:
            mlflow.set_tags(values)


def train_and_validate(
    dataset_dir: Path,
    output_dir: Path,
    test_size: float,
    tracker: Tracker,
) -> dict:
    files = [p for label in LABELS for p in dataset_dir.joinpath(label).glob("*.wav")]
    fixed_frames = compute_fixed_frames(files)
    X, y, groups = load_dataset(dataset_dir, fixed_frames)

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_index, test_index = next(splitter.split(X, y, groups))
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X[train_index], y[train_index])
    predictions = model.predict(X[test_index])
    probabilities = model.predict_proba(X[test_index])
    training_started = time.perf_counter()

    metrics = {
        "accuracy": float(accuracy_score(y[test_index], predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test_index], predictions)),
        "confusion_matrix": confusion_matrix(y[test_index], predictions).tolist(),
        "classification_report": classification_report(
            y[test_index], predictions, target_names=LABELS, output_dict=True, zero_division=0
        ),
        "train_samples": int(len(train_index)),
        "test_samples": int(len(test_index)),
        "test_patients": int(len(set(groups[test_index]))),
        "probability_columns": list(LABELS),
    }
    if probabilities.shape[1] != len(LABELS):
        raise RuntimeError("Le modele n'a pas produit les deux probabilites attendues.")

    final_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    final_model.fit(X, y)
    training_time_seconds = time.perf_counter() - training_started
    summary_metrics = {
        "accuracy": float(accuracy_score(y[test_index], predictions)),
        "abnormal_recall": float(recall_score(y[test_index], predictions, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y[test_index], predictions, pos_label=1, zero_division=0)),
        "training_time_seconds": float(training_time_seconds),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "validation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(final_model, handle)
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": "decision_tree",
                "feature_type": "mel_spectrogram_flatten",
                "fixed_frames": fixed_frames,
                "classes": list(LABELS),
                "metrics": metrics,
            },
            indent=2,
        )
    )
    if tracker.enabled:
        tracker.metrics(
            {
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "normal_precision": metrics["classification_report"]["normal"]["precision"],
                "normal_recall": metrics["classification_report"]["normal"]["recall"],
                "abnormal_precision": metrics["classification_report"]["abnormal"]["precision"],
                "abnormal_recall": metrics["classification_report"]["abnormal"]["recall"],
            }
        )
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(metadata_path))
        signature = infer_signature(X[:5], final_model.predict(X[:5]))
        mlflow.sklearn.log_model(
            final_model,
            artifact_path="model",
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        client = MlflowClient()
        versions = client.search_model_versions(f"run_id = '{mlflow.active_run().info.run_id}'")
        version = max(int(item.version) for item in versions)
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", str(version))
        print(f"Model Registry : {REGISTERED_MODEL_NAME} version {version} (alias 'champion')")
    return {**metrics, **summary_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrainement valide de l'arbre de decision PCG")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "models" / "decision_tree")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-mlflow", action="store_true", help="desactive le suivi MLflow")
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.4:
        parser.error("--test-size doit etre compris entre 0.1 et 0.4")
    tracker = Tracker(enabled=not args.no_mlflow)
    tracker.setup()
    with tracker.run("decision_tree_benchmark") as parent_run:
        tracker.params(
            {
                "model_family": "decision_tree",
                "criterion": "gini",
                "max_depth": 12,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "test_size": args.test_size,
                "split": "GroupShuffleSplit by patient",
                "random_state": 42,
            }
        )
        tracker.tags({"stage": "benchmark", "model_family": "decision_tree"})
        with tracker.run("decision_tree_final", nested=True):
            metrics = train_and_validate(args.dataset, args.output, args.test_size, tracker)
        if tracker.enabled and parent_run is not None:
            tracker.metrics(
                {
                    "accuracy": metrics["accuracy"],
                    "abnormal_recall": metrics["abnormal_recall"],
                    "f1_score": metrics["f1_score"],
                    "training_time_seconds": metrics["training_time_seconds"],
                }
            )
    print(
        f"accuracy={metrics['accuracy']:.4f} "
        f"abnormal_recall={metrics['abnormal_recall']:.4f} "
        f"f1_score={metrics['f1_score']:.4f} "
        f"training_time_seconds={metrics['training_time_seconds']:.2f}"
    )


if __name__ == "__main__":
    main()
