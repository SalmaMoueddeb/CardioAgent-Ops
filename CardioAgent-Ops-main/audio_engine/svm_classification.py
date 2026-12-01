"""
svm_classification.py — Service 3 (audio_engine), SVM + MLflow tracking.

MLflow conventions (5 metrics):
  accuracy, abnormal_recall, abnormal_precision, f1_score, training_time_seconds

Threshold selection: max F1 s.t. abnormal_recall >= 0.85 (fallback: max recall).
Cross-validation: StratifiedKFold(3, shuffle=True, random_state=42).
Best fold: max F1 among folds with recall>=0.85, else max recall.

Visualizations saved to audio_engine/outputs/figures/*.png and MLflow artifacts:
  - svm_confusion_folds.png       : 1×3 per-fold confusion matrices
  - svm_threshold_sweeps.png      : recall/F1 vs threshold, one line per fold
  - svm_learning_curve.png        : train vs val score vs training size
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import librosa

from features import (
    SR,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
    compute_fixed_frames,
    extract_mfcc_features,
    extract_mel_feature,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
MODEL_DIR = HERE / "models" / "svm"
DATASET_DIR = HERE.parent / "api" / "ourdataset" / "train"
CACHE_DIR = HERE / "cache"
OUTPUT_DIR = HERE / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

N_FOLDS = 3
RANDOM_STATE = 42
KERNELS = ["linear", "rbf"]

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-svm"

RECALL_THRESHOLD = 0.85
THR_GRID = np.arange(0.10, 0.9001, 0.05)


# ---------------------------------------------------------------------------
# MLflow tracker wrapper
# ---------------------------------------------------------------------------
class Tracker:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def setup(self) -> None:
        if not self.enabled:
            return
        try:
            urllib.request.urlopen(f"{MLFLOW_TRACKING_URI}/health", timeout=5)
        except Exception as exc:
            raise SystemExit(
                f"MLflow unreachable at {MLFLOW_TRACKING_URI} ({exc}).\n"
                "Start the server: docker compose up -d mlflow-server\n"
                "or rerun with --no-mlflow."
            )
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "600")
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        print(f"MLflow active -> {MLFLOW_TRACKING_URI} (experiment: {MLFLOW_EXPERIMENT})")

    def run(self, name: str, nested: bool = False):
        return mlflow.start_run(run_name=name, nested=nested) if self.enabled else nullcontext()

    def params(self, d: dict) -> None:
        if self.enabled:
            mlflow.log_params(d)

    def metrics(self, d: dict, step: int | None = None) -> None:
        if self.enabled:
            mlflow.log_metrics(d, step=step)

    def tags(self, d: dict) -> None:
        if self.enabled:
            mlflow.set_tags(d)

    def artifact(self, path: Path) -> None:
        if self.enabled:
            mlflow.log_artifact(str(path))


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def collect_files() -> list[tuple[Path, int]]:
    normal_files = sorted((DATASET_DIR / "normal").glob("*.wav"))
    abnormal_files = sorted((DATASET_DIR / "abnormal").glob("*.wav"))
    print(f"Files found -> normal: {len(normal_files)}  abnormal: {len(abnormal_files)}")
    return [(fp, 0) for fp in normal_files] + [(fp, 1) for fp in abnormal_files]


def build_dataset(feature_type: str) -> tuple[np.ndarray, np.ndarray, int]:
    cache_path = CACHE_DIR / f"{feature_type}_features.pkl"
    if cache_path.exists():
        print(f"Loading cached features: {cache_path}")
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        return cache["X"], cache["y"], cache["fixed_frames"]

    files = collect_files()
    fixed_frames = 0
    if feature_type == "mel":
        print("\nStep 1/2: computing fixed_frames over entire dataset …")
        fixed_frames = compute_fixed_frames([fp for fp, _ in files])

    print(f"\nExtracting features ({feature_type}) …")
    X, y = [], []
    for i, (fp, label) in enumerate(files):
        try:
            if feature_type == "mel":
                feat, _ = extract_mel_feature(fp, fixed_frames)
            else:
                signal, sr = librosa.load(fp, sr=SR)
                feat = extract_mfcc_features(signal, sr)
        except Exception as exc:
            print(f"Error on {fp}: {exc}")
            continue
        X.append(feat)
        y.append(label)
        if i % 200 == 0:
            print(f"  {i}/{len(files)} processed …")

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.int64)
    print(f"\nX shape: {X_arr.shape} | y shape: {y_arr.shape}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"X": X_arr, "y": y_arr, "fixed_frames": fixed_frames}, f)
    return X_arr, y_arr, fixed_frames


# ---------------------------------------------------------------------------
# Metric helpers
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
    """Return (best_threshold, best_metrics, sweep_data).

    sweep_data: list of (threshold, recall, f1) for every grid point.
    Selection: max F1 among thr with recall>=0.85; fallback: max recall.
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

    return thr, best_m, sweep


# ---------------------------------------------------------------------------
# K-fold CV
# ---------------------------------------------------------------------------
def run_kfold_svm(
    X: np.ndarray,
    y: np.ndarray,
    kernel: str,
) -> tuple[list[dict], list[list[tuple[float, float, float]]]]:
    """Run 3-fold CV for a given SVM kernel.

    Returns (fold_records, per_fold_sweeps).
    Each fold_record has keys:
      fold, threshold, training_time_seconds,
      metrics (tuned), metrics_argmax,
      confusion_matrix (ndarray)
    """
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_records: list[dict] = []
    per_fold_sweeps: list[list[tuple[float, float, float]]] = []

    print(f"\n{'='*55}\nSVM kernel={kernel.upper()}\n{'='*55}")
    for fold_num, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_val_sc = scaler.transform(X_val)

        base_model = SVC(kernel=kernel, class_weight="balanced", probability=True)
        t0 = time.perf_counter()
        base_model.fit(X_train_sc, y_train)
        fit_seconds = time.perf_counter() - t0

        proba = base_model.predict_proba(X_val_sc)
        thr, tuned_m, sweep = tune_threshold(proba, y_val)
        tuned_m["training_time_seconds"] = float(fit_seconds)

        argmax_preds = np.argmax(proba, axis=1)
        argmax_m = classification_metrics(y_val, argmax_preds)
        argmax_m["training_time_seconds"] = float(fit_seconds)

        cm = confusion_matrix(y_val, (proba[:, 1] >= thr).astype(np.int64), labels=[0, 1])

        record = {
            "fold": fold_num,
            "kernel": kernel,
            "threshold": float(thr),
            "training_time_seconds": float(fit_seconds),
            "metrics": tuned_m,
            "metrics_argmax": argmax_m,
            "confusion_matrix": cm,
        }
        fold_records.append(record)
        per_fold_sweeps.append(sweep)

        print(
            f"  Fold {fold_num}/{N_FOLDS} [thr={thr:.2f}]: "
            f"accuracy={tuned_m['accuracy']:.3f}  "
            f"abnormal_recall={tuned_m['abnormal_recall']:.3f}  "
            f"abnormal_precision={tuned_m['abnormal_precision']:.3f}  "
            f"f1_score={tuned_m['f1_score']:.3f}  "
            f"training_time_seconds={fit_seconds:.2f}  "
            f"[argmax f1={argmax_m['f1_score']:.3f}]"
        )

    # --- summary
    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision", "f1_score", "training_time_seconds"]
    vals = {k: [r["metrics"][k] for r in fold_records] for k in metric_keys}
    means = {k: float(np.mean(vals[k])) for k in metric_keys}
    stds  = {k: float(np.std(vals[k]))  for k in metric_keys}

    print(f"\n  MEAN ± STD [{kernel.upper()}]:")
    for k in metric_keys:
        print(f"    {k}: {means[k]:.4f} ± {stds[k]:.4f}")

    best = select_best_fold(fold_records)
    print(f"\n  BEST fold {best['fold']}: " + " ".join(f"{k}={best['metrics'][k]:.4f}" for k in metric_keys))

    return fold_records, per_fold_sweeps


def select_best_fold(fold_records: list[dict]) -> dict:
    constrained = [r for r in fold_records if r["metrics"]["abnormal_recall"] >= RECALL_THRESHOLD]
    pool = constrained if constrained else fold_records
    return max(pool, key=lambda r: (r["metrics"]["f1_score"], r["metrics"]["abnormal_recall"]))


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def plot_confusion_folds(fold_records: list[dict], kernel: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, N_FOLDS, figsize=(4 * N_FOLDS, 4))
    for col, r in enumerate(fold_records):
        ax = axes[col]
        disp = ConfusionMatrixDisplay(r["confusion_matrix"], display_labels=["Normal", "Abnormal"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Fold {r['fold']}  thr={r['threshold']:.2f}")
    fig.suptitle(f"SVM {kernel.upper()} — per-fold confusion matrices", fontsize=11)
    plt.tight_layout()
    out = FIGURES_DIR / f"svm_{kernel}_confusion_folds.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


def plot_threshold_sweeps(
    per_fold_sweeps: list[list[tuple[float, float, float]]],
    kernel: str,
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.tab10.colors
    for fold_idx, sweep in enumerate(per_fold_sweeps):
        thrs  = [s[0] for s in sweep]
        recs  = [s[1] for s in sweep]
        f1s   = [s[2] for s in sweep]
        label = f"Fold {fold_idx+1}"
        ax_r.plot(thrs, recs, color=colors[fold_idx], marker="o", markersize=3, label=label)
        ax_f.plot(thrs, f1s,  color=colors[fold_idx], marker="o", markersize=3, label=label)

    for ax in (ax_r, ax_f):
        ax.axvline(0.5, linestyle="--", color="gray", alpha=0.5, label="thr=0.5")
        ax.set_xlabel("Threshold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    ax_r.set_ylabel("Abnormal Recall")
    ax_r.set_title(f"SVM {kernel.upper()} — Recall vs Threshold")
    ax_r.axhline(RECALL_THRESHOLD, linestyle=":", color="red", alpha=0.7, label="recall≥0.85")
    ax_f.set_ylabel("F1 Score")
    ax_f.set_title(f"SVM {kernel.upper()} — F1 vs Threshold")
    plt.tight_layout()
    out = FIGURES_DIR / f"svm_{kernel}_threshold_sweeps.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


def plot_learning_curve(X: np.ndarray, y: np.ndarray, kernel: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = SVC(kernel=kernel, class_weight="balanced")
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_scaled, y,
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
    ax.set_title(f"SVM {kernel.upper()} — Learning Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = FIGURES_DIR / f"svm_{kernel}_learning_curve.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure: {out}")
    return out


# ---------------------------------------------------------------------------
# Metadata + CSV
# ---------------------------------------------------------------------------
def save_metadata_and_csv(
    fold_records: list[dict],
    best_fold: dict,
    kernel: str,
) -> tuple[Path, Path]:
    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision", "f1_score", "training_time_seconds"]
    vals = {k: [r["metrics"][k] for r in fold_records] for k in metric_keys}
    means = {k: float(np.mean(vals[k])) for k in metric_keys}
    stds  = {k: float(np.std(vals[k]))  for k in metric_keys}

    per_fold_table = [
        {
            "fold": r["fold"],
            "threshold": r["threshold"],
            **{k: r["metrics"][k] for k in metric_keys},
        }
        for r in fold_records
    ]

    metadata = {
        "model_name": "svm",
        "kernel": kernel,
        "cv": f"StratifiedKFold({N_FOLDS}, shuffle=True, seed={RANDOM_STATE})",
        "best_fold": best_fold["fold"],
        "best_threshold": best_fold["threshold"],
        "per_fold_table": per_fold_table,
        "mean_metrics": means,
        "std_metrics": stds,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = MODEL_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Metadata saved: {metadata_path}")

    # CSV: rows mean + best_fold
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"svm_{kernel}_results.csv"
    rows = [
        {"kind": "mean", **means},
        {"kind": "best_fold", **{k: best_fold["metrics"][k] for k in metric_keys}},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"CSV saved: {csv_path}")
    return metadata_path, csv_path


# ---------------------------------------------------------------------------
# Final model save + MLflow register
# ---------------------------------------------------------------------------
def save_final_model(
    X: np.ndarray,
    y: np.ndarray,
    kernel: str,
    fixed_frames: int,
    feature_type: str,
    best_fold: dict,
    mean_metrics: dict,
    std_metrics: dict,
    tracker: Tracker,
    metadata_path: Path,
) -> None:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base_model = SVC(kernel=kernel, class_weight="balanced", probability=True)
    model = CalibratedClassifierCV(base_model, ensemble=False)
    model.fit(X_scaled, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nFinal model ({kernel}) + scaler saved to {MODEL_DIR}/")

    if tracker.enabled:
        pipeline = Pipeline([("scaler", scaler), ("svm", model)])
        signature = infer_signature(X[:5], pipeline.predict(X[:5]))

        with tracker.run(f"svm_final_{kernel}", nested=True) as run:
            tracker.params({
                "kernel": kernel,
                "class_weight": "balanced",
                "calibration": "CalibratedClassifierCV(ensemble=False)",
                "n_samples": len(y),
                "n_features": X.shape[1],
                "best_fold": best_fold["fold"],
                "best_threshold": best_fold["threshold"],
                "feature_type": feature_type,
                "fixed_frames": fixed_frames,
            })
            # 5 canonical mean metrics + stds
            tracker.metrics({
                "accuracy": mean_metrics["accuracy"],
                "abnormal_recall": mean_metrics["abnormal_recall"],
                "abnormal_precision": mean_metrics["abnormal_precision"],
                "f1_score": mean_metrics["f1_score"],
                "training_time_seconds": mean_metrics["training_time_seconds"],
                "accuracy_std": std_metrics["accuracy"],
                "abnormal_recall_std": std_metrics["abnormal_recall"],
                "abnormal_precision_std": std_metrics["abnormal_precision"],
                "f1_score_std": std_metrics["f1_score"],
                "training_time_seconds_std": std_metrics.get("training_time_seconds", 0.0),
            })
            tracker.artifact(metadata_path)
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                signature=signature,
                registered_model_name=REGISTERED_MODEL_NAME,
            )
            client = MlflowClient()
            versions = client.search_model_versions(f"run_id = '{run.info.run_id}'")
            version = max(int(v.version) for v in versions)
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", str(version))
            print(f"Model Registry: {REGISTERED_MODEL_NAME} v{version} (alias 'champion')")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="SVM training (audio_engine) with MLflow tracking")
    parser.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking")
    parser.add_argument("--features", choices=("mel", "mfcc"), default="mel")
    parser.add_argument("--kernel", choices=KERNELS + ["all"], default="all",
                        help="SVM kernel to use (default: run both)")
    args = parser.parse_args()

    tracker = Tracker(enabled=not args.no_mlflow)
    tracker.setup()

    print("Loading / building feature dataset …")
    X, y, fixed_frames = build_dataset(args.features)
    print(f"Class distribution -> Normal: {(y == 0).sum()}  Abnormal: {(y == 1).sum()}\n")

    kernels_to_run = KERNELS if args.kernel == "all" else [args.kernel]

    with tracker.run(f"svm_benchmark_{args.features}"):
        tracker.params({
            "n_samples": len(y),
            "n_normal": int((y == 0).sum()),
            "n_abnormal": int((y == 1).sum()),
            "n_features": X.shape[1],
            "feature_type": args.features,
            "sample_rate": SR,
            "fixed_frames": fixed_frames,
            "n_folds": N_FOLDS,
            "random_state": RANDOM_STATE,
            "kernels": str(kernels_to_run),
        })
        tracker.tags({"stage": "benchmark", "model_family": "svm"})

        all_fold_records: list[dict] = []
        figure_paths: list[Path] = []

        for kernel in kernels_to_run:
            with tracker.run(f"svm_{kernel}", nested=True):
                tracker.params({
                    "kernel": kernel,
                    "class_weight": "balanced",
                    "scaler": "StandardScaler",
                    "cv": f"StratifiedKFold({N_FOLDS}, shuffle=True, seed={RANDOM_STATE})",
                })

                fold_records, per_fold_sweeps = run_kfold_svm(X, y, kernel)
                all_fold_records.extend(fold_records)

                # --- per-fold metrics to MLflow
                metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision",
                               "f1_score", "training_time_seconds"]
                for r in fold_records:
                    tracker.metrics(
                        {k: r["metrics"][k] for k in metric_keys},
                        step=r["fold"],
                    )

                # --- mean / std to MLflow
                vals = {k: [r["metrics"][k] for r in fold_records] for k in metric_keys}
                means = {k: float(np.mean(vals[k])) for k in metric_keys}
                stds  = {k: float(np.std(vals[k]))  for k in metric_keys}
                tracker.metrics(
                    {f"mean_{k}": means[k] for k in metric_keys}
                    | {f"{k}_std": stds[k] for k in metric_keys}
                )

                best_fold = select_best_fold(fold_records)
                tracker.params({"best_fold": best_fold["fold"], "best_threshold": best_fold["threshold"]})
                tracker.metrics({"best_fold_f1": best_fold["metrics"]["f1_score"],
                                 "best_fold_recall": best_fold["metrics"]["abnormal_recall"]})

                # --- save metadata + CSV
                metadata_path, csv_path = save_metadata_and_csv(fold_records, best_fold, kernel)

                # --- visualizations
                fig_cm   = plot_confusion_folds(fold_records, kernel)
                fig_thr  = plot_threshold_sweeps(per_fold_sweeps, kernel)
                fig_lc   = plot_learning_curve(X, y, kernel)
                figure_paths.extend([fig_cm, fig_thr, fig_lc])
                for p in [fig_cm, fig_thr, fig_lc, csv_path, metadata_path]:
                    tracker.artifact(p)

                # --- final model (register champion)
                save_final_model(
                    X, y, kernel, fixed_frames, args.features,
                    best_fold=best_fold,
                    mean_metrics=means,
                    std_metrics=stds,
                    tracker=tracker,
                    metadata_path=metadata_path,
                )

    if tracker.enabled:
        print(f"\nMLflow results: {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()
