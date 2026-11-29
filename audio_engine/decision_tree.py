"""Train the decision-tree PCG classifier with stratified K-fold cross-validation.

MLflow conventions (5 metrics):
  accuracy, abnormal_recall, abnormal_precision, f1_score, training_time_seconds

Threshold selection: max F1 s.t. abnormal_recall >= 0.85 (fallback: max recall).
Cross-validation: StratifiedKFold(3, shuffle=True, random_state=42).
Best fold: max F1 among folds with recall >= 0.85, else max recall.

Visualizations saved to audio_engine/outputs/figures/*.png and MLflow artifacts:
  - decision_tree_confusion_folds.png   : 1×3 per-fold confusion matrices
  - decision_tree_threshold_sweeps.png  : recall/F1 vs threshold, one line per fold
  - decision_tree_learning_curve.png    : train vs val score vs training size
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier

from features import compute_fixed_frames, extract_mel_feature

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABELS = ("normal", "abnormal")
RANDOM_STATE = 42
N_SPLITS = 3
RECALL_THRESHOLD = 0.85
THR_GRID = np.arange(0.10, 0.9001, 0.05)

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-decision-tree"

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"
DEFAULT_OUTPUT  = Path(__file__).resolve().parent / "models" / "decision_tree"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "outputs" / "decision_tree_results.csv"
FIGURES_DIR     = Path(__file__).resolve().parent / "outputs" / "figures"


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def collect_files(dataset_dir: Path) -> tuple[list[Path], np.ndarray]:
    files: list[Path] = []
    labels: list[int] = []
    for label_index, label in enumerate(LABELS):
        label_files = sorted((dataset_dir / label).glob("*.wav"))
        files.extend(label_files)
        labels.extend([label_index] * len(label_files))
    if not files or len(set(labels)) != len(LABELS):
        raise ValueError("Dataset must contain files in both 'normal' and 'abnormal' subdirs.")
    return files, np.asarray(labels, dtype=np.int64)


def build_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    files, labels = collect_files(dataset_dir)
    fixed_frames = compute_fixed_frames(files)
    features: list[np.ndarray] = []
    valid_labels: list[int] = []
    for file_path, label in zip(files, labels):
        try:
            vector, _ = extract_mel_feature(file_path, fixed_frames)
        except Exception as exc:
            print(f"Skipping {file_path}: {exc}")
            continue
        features.append(vector)
        valid_labels.append(int(label))
    if not features or len(set(valid_labels)) != len(LABELS):
        raise ValueError("No valid dataset with both classes.")
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(valid_labels, dtype=np.int64),
        fixed_frames,
    )


# ---------------------------------------------------------------------------
# Metric & threshold helpers
# ---------------------------------------------------------------------------
def classification_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "abnormal_recall": float(recall_score(targets, predictions, pos_label=1, zero_division=0)),
        "abnormal_precision": float(precision_score(targets, predictions, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(targets, predictions, pos_label=1, zero_division=0)),
    }


def tune_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, dict[str, float], list[tuple[float, float, float]]]:
    """Return (best_threshold, best_metrics, sweep).

    sweep: list of (threshold, recall, f1) for every grid point.
    Selection rule: max F1 s.t. recall >= 0.85; fallback: max recall.
    """
    sweep: list[tuple[float, float, float]] = []
    all_candidates: list[tuple[float, dict[str, float]]] = []
    constrained: list[tuple[float, dict[str, float]]] = []

    for thr in THR_GRID:
        preds = (probabilities[:, 1] >= thr).astype(np.int64)
        m = classification_metrics(targets, preds)
        sweep.append((float(thr), m["abnormal_recall"], m["f1_score"]))
        all_candidates.append((float(thr), m))
        if m["abnormal_recall"] >= RECALL_THRESHOLD:
            constrained.append((float(thr), m))

    if constrained:
        thr, best_m = max(constrained, key=lambda c: (c[1]["f1_score"], c[1]["abnormal_recall"]))
    else:
        print(
            "Warning: no threshold achieves abnormal_recall >= 0.85; "
            "falling back to max recall."
        )
        thr, best_m = max(all_candidates, key=lambda c: (c[1]["abnormal_recall"], c[1]["f1_score"]))

    return float(thr), best_m, sweep


def select_best_fold(folds: list[dict]) -> dict:
    constrained = [f for f in folds if f["metrics"]["abnormal_recall"] >= RECALL_THRESHOLD]
    pool = constrained if constrained else folds
    return max(pool, key=lambda f: (f["metrics"]["f1_score"], f["metrics"]["abnormal_recall"]))


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def plot_confusion_folds(fold_records: list[dict]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, N_SPLITS, figsize=(4 * N_SPLITS, 4))
    for col, r in enumerate(fold_records):
        ax = axes[col]
        preds_thr = r["preds_thr"]
        targets = r["targets"]
        cm = confusion_matrix(targets, preds_thr, labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Abnormal"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Fold {r['fold']}  thr={r['threshold']:.2f}")
    fig.suptitle("Decision Tree — per-fold confusion matrices", fontsize=11)
    plt.tight_layout()
    out = FIGURES_DIR / "decision_tree_confusion_folds.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


def plot_threshold_sweeps(fold_records: list[dict]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.tab10.colors
    for fold_idx, r in enumerate(fold_records):
        sweep = r["sweep"]
        thrs = [s[0] for s in sweep]
        recs = [s[1] for s in sweep]
        f1s  = [s[2] for s in sweep]
        label = f"Fold {r['fold']}"
        ax_r.plot(thrs, recs, color=colors[fold_idx], marker="o", markersize=3, label=label)
        ax_f.plot(thrs, f1s,  color=colors[fold_idx], marker="o", markersize=3, label=label)

    for ax in (ax_r, ax_f):
        ax.axvline(0.5, linestyle="--", color="gray", alpha=0.5, label="thr=0.5")
        ax.set_xlabel("Threshold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    ax_r.set_ylabel("Abnormal Recall")
    ax_r.set_title("Decision Tree — Recall vs Threshold")
    ax_r.axhline(RECALL_THRESHOLD, linestyle=":", color="red", alpha=0.7, label="recall≥0.85")
    ax_f.set_ylabel("F1 Score")
    ax_f.set_title("Decision Tree — F1 vs Threshold")
    plt.tight_layout()
    out = FIGURES_DIR / "decision_tree_threshold_sweeps.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


def plot_learning_curve_dt(X: np.ndarray, y: np.ndarray) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=1,
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train F1")
    ax.fill_between(train_sizes,
                    train_scores.mean(axis=1) - train_scores.std(axis=1),
                    train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.15)
    ax.plot(train_sizes, val_scores.mean(axis=1), "s--", label="Val F1")
    ax.fill_between(train_sizes,
                    val_scores.mean(axis=1) - val_scores.std(axis=1),
                    val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.15)
    ax.set_xlabel("Training samples")
    ax.set_ylabel("F1 Score (abnormal)")
    ax.set_title("Decision Tree — Learning Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = FIGURES_DIR / "decision_tree_learning_curve.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


# ---------------------------------------------------------------------------
# K-fold training
# ---------------------------------------------------------------------------
def train_kfold(
    X: np.ndarray,
    y: np.ndarray,
    *,
    output_dir: Path,
    results_path: Path,
    tracker,
) -> tuple[dict, dict, list[dict]]:
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_records: list[dict] = []

    for fold_number, (train_index, val_index) in enumerate(splitter.split(X, y), start=1):
        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        t0 = time.perf_counter()
        model.fit(X[train_index], y[train_index])
        fit_seconds = time.perf_counter() - t0

        proba = model.predict_proba(X[val_index])
        if proba.shape[1] != len(LABELS):
            raise RuntimeError("Model did not produce both class probabilities.")

        thr, tuned_m, sweep = tune_threshold(proba, y[val_index])
        tuned_m["training_time_seconds"] = float(fit_seconds)

        argmax_preds = np.argmax(proba, axis=1)
        argmax_m = classification_metrics(y[val_index], argmax_preds)
        argmax_m["training_time_seconds"] = float(fit_seconds)

        record = {
            "fold": fold_number,
            "threshold": float(thr),
            "training_time_seconds": float(fit_seconds),
            "metrics": tuned_m,
            "metrics_argmax": argmax_m,
            # kept for visualization only
            "targets": y[val_index].copy(),
            "preds_thr": (proba[:, 1] >= thr).astype(np.int64),
            "sweep": sweep,
        }
        fold_records.append(record)

        print(
            f"Fold {fold_number}/{N_SPLITS} [thr={thr:.2f}]: "
            f"accuracy={tuned_m['accuracy']:.4f}  "
            f"abnormal_recall={tuned_m['abnormal_recall']:.4f}  "
            f"f1_score={tuned_m['f1_score']:.4f}  "
            f"[argmax: acc={argmax_m['accuracy']:.4f}  f1={argmax_m['f1_score']:.4f}]"
        )

    # --- summary
    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision", "f1_score", "training_time_seconds"]
    vals = {k: [r["metrics"][k] for r in fold_records] for k in metric_keys}
    mean_metrics = {k: float(np.mean(vals[k])) for k in metric_keys}
    std_metrics  = {k: float(np.std(vals[k]))  for k in metric_keys}

    print("\nMEAN ± STD:")
    for k in metric_keys:
        print(f"  {k}: {mean_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

    best_fold = select_best_fold(fold_records)
    print(
        f"\nBEST fold {best_fold['fold']}: "
        + " ".join(f"{k}={best_fold['metrics'][k]:.4f}" for k in metric_keys)
    )

    # --- retrain final model on all data
    final_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    final_model.fit(X, y)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(final_model, handle)

    # --- metadata.json
    per_fold_table = [
        {
            "fold": r["fold"],
            "threshold": r["threshold"],
            **{k: r["metrics"][k] for k in metric_keys},
        }
        for r in fold_records
    ]
    metadata = {
        "model_name": "decision_tree",
        "feature_type": "mel_spectrogram_flatten",
        "classes": list(LABELS),
        "cv": f"StratifiedKFold({N_SPLITS}, shuffle=True, seed={RANDOM_STATE})",
        "hyperparameters": {
            "criterion": "gini",
            "max_depth": 12,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
        },
        "best_fold": best_fold["fold"],
        "best_threshold": best_fold["threshold"],
        "per_fold_table": per_fold_table,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    # --- CSV (rows: mean, best_fold)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", *metric_keys])
        writer.writeheader()
        writer.writerow({"kind": "mean", **mean_metrics})
        writer.writerow({"kind": "best_fold", **{k: best_fold["metrics"][k] for k in metric_keys}})

    # --- MLflow: mean metrics, stds, best_fold param, metadata artifact, register+alias
    if tracker.enabled:
        tracker.metrics(mean_metrics)
        mlflow.log_metrics({f"{k}_std": std_metrics[k] for k in metric_keys})
        mlflow.log_param("best_fold", best_fold["fold"])
        mlflow.log_param("best_threshold", best_fold["threshold"])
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
        print(f"Model Registry: {REGISTERED_MODEL_NAME} v{version} (alias 'champion')")

    return mean_metrics, best_fold, fold_records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Decision Tree PCG — stratified K-fold CV")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output",  type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking")
    args = parser.parse_args()

    tracker_enabled = not args.no_mlflow
    if tracker_enabled:
        try:
            urllib.request.urlopen(f"{MLFLOW_TRACKING_URI}/health", timeout=5)
        except Exception as exc:
            raise SystemExit(
                f"MLflow unreachable at {MLFLOW_TRACKING_URI} ({exc}). "
                "Start mlflow-server or use --no-mlflow."
            )
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    class Tracker:
        enabled = tracker_enabled

        def metrics(self, values: dict) -> None:
            if self.enabled:
                mlflow.log_metrics({k: float(v) for k, v in values.items()})

    X, y, fixed_frames = build_dataset(args.dataset)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, fixed_frames={fixed_frames}")

    run_ctx = mlflow.start_run(run_name="decision_tree_kfold") if tracker_enabled else nullcontext()
    with run_ctx:
        if tracker_enabled:
            mlflow.log_params({
                "model_family": "decision_tree",
                "cv": f"StratifiedKFold({N_SPLITS}, shuffle=True, seed={RANDOM_STATE})",
                "criterion": "gini",
                "max_depth": 12,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
                "fixed_frames": fixed_frames,
            })

        mean_metrics, best_fold, fold_records = train_kfold(
            X, y,
            output_dir=args.output,
            results_path=args.results,
            tracker=Tracker(),
        )

        # --- visualizations (outside MLflow log but paths logged as artifacts)
        fig_cm  = plot_confusion_folds(fold_records)
        fig_thr = plot_threshold_sweeps(fold_records)
        fig_lc  = plot_learning_curve_dt(X, y)
        if tracker_enabled:
            for fig_path in (fig_cm, fig_thr, fig_lc):
                mlflow.log_artifact(str(fig_path))

    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision", "f1_score", "training_time_seconds"]
    print(
        f"\nMEAN over {N_SPLITS} folds: "
        + "  ".join(f"{k}={mean_metrics[k]:.4f}" for k in metric_keys)
    )
    print(
        f"BEST fold {best_fold['fold']}: "
        + "  ".join(f"{k}={best_fold['metrics'][k]:.4f}" for k in metric_keys)
    )


if __name__ == "__main__":
    main()
