"""
svm_classification.py — Service 3 (audio_engine), brique SVM + suivi MLflow.

Version allegee : seulement 5 metriques sont enregistrees dans MLflow
(accuracy, abnormal_recall, abnormal_precision, f1, training_time_seconds).
Les matrices de confusion et courbes ROC restent disponibles en ARTEFACTS
(figures PNG) mais ne polluent plus la liste des metriques.

Points cles conserves :
  1. fixed_frames calcule une fois sur TOUT le dataset, sauvegarde dans metadata.json.
  2. StandardScaler + class_weight="balanced" (dataset desequilibre).
  3. echantillonnage a 2000Hz.
  4. K-fold stratifie en memoire.
  5. Selection du meilleur noyau = recall moyen maximal sur la classe pathologique.
"""

import argparse
import json
import os
import pickle
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from features import (
    compute_fixed_frames,
    extract_mel_feature,
    SR,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
MODEL_DIR = HERE / "models" / "svm"
DATASET_DIR = HERE.parent / "api" / "ourdataset" / "train"
CACHE_DIR = HERE / "cache"
FEATURES_CACHE = CACHE_DIR / "mel_features.pkl"
OUTPUT_DIR = HERE / "outputs"

N_FOLDS = 3
RANDOM_STATE = 1
KERNELS = ["linear", "rbf"]

# Les 5 SEULES metriques enregistrees dans MLflow (par fold + moyennes).
# "recall" / "precision" / "f1" = calcules avec pos_label=1 = classe "abnormal".
LOGGED = ["accuracy", "recall", "precision", "f1", "fit_seconds"]
NON_SCALAR = {"confusion_matrix"}

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-svm"


# ---------------------------------------------------------------------------
# MLflow : petit wrapper qui ne fait rien si --no-mlflow
# ---------------------------------------------------------------------------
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
                f"MLflow injoignable sur {MLFLOW_TRACKING_URI} ({exc}).\n"
                "Demarre le serveur : docker compose up -d mlflow-server\n"
                "ou relance ce script avec --no-mlflow."
            )
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "600")
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        print(f"MLflow actif -> {MLFLOW_TRACKING_URI} (experiment: {MLFLOW_EXPERIMENT})")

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
# Construction du dataset de features (avec cache)
# ---------------------------------------------------------------------------
def collect_files() -> list[tuple[Path, int]]:
    normal_files = sorted((DATASET_DIR / "normal").glob("*.wav"))
    abnormal_files = sorted((DATASET_DIR / "abnormal").glob("*.wav"))
    print(f"Fichiers trouves -> normal: {len(normal_files)} abnormal: {len(abnormal_files)}")
    return [(fp, 0) for fp in normal_files] + [(fp, 1) for fp in abnormal_files]


def build_dataset() -> tuple[np.ndarray, np.ndarray, int]:
    if FEATURES_CACHE.exists():
        print(f"Chargement des features existantes: {FEATURES_CACHE}")
        with open(FEATURES_CACHE, "rb") as f:
            cache = pickle.load(f)
        return cache["X"], cache["y"], cache["fixed_frames"]

    files = collect_files()

    print("\nEtape 1/2 : analyse des durees (sur TOUT le dataset)...")
    fixed_frames = compute_fixed_frames([fp for fp, _ in files])

    print("\nEtape 2/2 : extraction des spectrogrammes Mel...")
    X, y = [], []
    for i, (fp, label) in enumerate(files):
        try:
            feat, _duration = extract_mel_feature(fp, fixed_frames)
        except Exception as exc:
            print(f"Erreur sur {fp}: {exc}")
            continue
        X.append(feat)
        y.append(label)
        if i % 200 == 0:
            print(f"{i}/{len(files)} traites...")

    X = np.array(X)
    y = np.array(y)
    print(f"\nX shape: {X.shape} | y shape: {y.shape}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_CACHE, "wb") as f:
        pickle.dump({"X": X, "y": y, "fixed_frames": fixed_frames}, f)

    return X, y, fixed_frames


# ---------------------------------------------------------------------------
# Validation croisee a 3 folds (en memoire)
# ---------------------------------------------------------------------------
def run_kfold_svm(X: np.ndarray, y: np.ndarray, kernel: str) -> list[dict]:
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_results = []

    for fold_num, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = SVC(kernel=kernel, class_weight="balanced")
        t_fit = time.perf_counter()
        model.fit(X_train_scaled, y_train)
        fit_seconds = time.perf_counter() - t_fit
        y_pred = model.predict(X_test_scaled)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        metrics = {
            "kernel": kernel,
            "fold": fold_num,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "accuracy": accuracy_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred, zero_division=0),        # classe abnormal
            "precision": precision_score(y_test, y_pred, zero_division=0),  # classe abnormal
            "f1": f1_score(y_test, y_pred, zero_division=0),                # classe abnormal
            "fit_seconds": fit_seconds,
            "confusion_matrix": cm,
        }
        fold_results.append(metrics)

        print(
            f"{kernel.upper()} fold {fold_num}: "
            f"accuracy={metrics['accuracy']:.3f} "
            f"abnormal_recall={metrics['recall']:.3f} "
            f"abnormal_precision={metrics['precision']:.3f} "
            f"f1_score={metrics['f1']:.3f} "
            f"training_time_seconds={metrics['fit_seconds']:.2f}"
        )

    return fold_results


# ---------------------------------------------------------------------------
# Resume (table + graphiques)
# ---------------------------------------------------------------------------
def summarize_results(all_results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in NON_SCALAR} for r in all_results])
    means = df.groupby("kernel").agg(
        accuracy=("accuracy", "mean"),
        abnormal_recall=("recall", "mean"),
        abnormal_precision=("precision", "mean"),
        f1_score=("f1", "mean"),
        training_time_seconds=("fit_seconds", "sum"),
    )
    print(means.round(3).to_string())
    return df


def plot_confusion_matrices(all_results: list[dict]) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(KERNELS), N_FOLDS, figsize=(4 * N_FOLDS, 4 * len(KERNELS)))

    for row, kernel in enumerate(KERNELS):
        kernel_results = [r for r in all_results if r["kernel"] == kernel]
        for col, r in enumerate(kernel_results):
            ax = axes[row, col] if len(KERNELS) > 1 else axes[col]
            disp = ConfusionMatrixDisplay(r["confusion_matrix"], display_labels=["Normal", "Abnormal"])
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{kernel.upper()} - Fold{r['fold']}")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "confusion_matrices_3folds.png"
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\nFigure sauvegardee : {out_path}")
    return out_path


def plot_kernel_comparison(df: pd.DataFrame) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    display_metrics = ["accuracy", "recall", "precision", "f1"]
    means = df.groupby("kernel")[display_metrics].mean()
    means = means.rename(columns={"recall": "abnormal_recall", "precision": "abnormal_precision", "f1": "f1_score"})

    ax = means.plot(kind="bar", ylim=(0, 1), figsize=(9, 5), rot=0)
    ax.set_title("Comparaison SVM Linear vs RBF (moyenne sur 3 folds)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = OUTPUT_DIR / "kernel_comparison_3folds.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Figure sauvegardee : {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Entrainement final + sauvegarde + enregistrement dans le Model Registry
# ---------------------------------------------------------------------------
def save_final_model(
    X: np.ndarray,
    y: np.ndarray,
    best_kernel: str,
    fixed_frames: int,
    cv_means: dict,
    tracker: Tracker,
) -> Path:
    """
    Entraine le modele retenu sur 100% des donnees, ecrit les artefacts
    utilises par le service d'inference (models/svm/model.pkl,
    models/svm/scaler.pkl, models/svm/metadata.json) et, si MLflow est actif,
    enregistre le modele dans le Model Registry (version + alias "champion").
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base_model = SVC(kernel=best_kernel, class_weight="balanced")
    model = CalibratedClassifierCV(base_model, ensemble=False)
    model.fit(X_scaled, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "model_name": "svm",
        "kernel": best_kernel,
        "feature_type": "mel_spectrogram_flatten",
        "fixed_frames": fixed_frames,
    }
    metadata_path = MODEL_DIR / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModele final ({best_kernel}), scaler et metadata.json sauvegardes dans {MODEL_DIR}/")

    if tracker.enabled:
        pipeline = Pipeline([("scaler", scaler), ("svm", model)])
        signature = infer_signature(X[:5], pipeline.predict(X[:5]))

        with tracker.run(f"svm_final_{best_kernel}", nested=True) as run:
            tracker.params(
                {
                    "kernel": best_kernel,
                    "class_weight": "balanced",
                    "calibration": "CalibratedClassifierCV(ensemble=False)",
                    "trained_on": "100% du dataset",
                    "n_samples": len(y),
                    "n_features": X.shape[1],
                }
            )
            # Seulement les 5 metriques cles (moyennes CV du noyau choisi).
            key_means = {
                "cv_mean_accuracy": float(cv_means["accuracy"]),
                "cv_mean_abnormal_recall": float(cv_means["recall"]),
                "cv_mean_abnormal_precision": float(cv_means["precision"]),
                "cv_mean_f1": float(cv_means["f1"]),
            }
            tracker.metrics(key_means)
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
            print(f"Model Registry : {REGISTERED_MODEL_NAME} version {version} (alias 'champion')")

    return metadata_path


# ---------------------------------------------------------------------------
# Point d'entree
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Entrainement SVM (Service 3) avec suivi MLflow")
    parser.add_argument("--no-mlflow", action="store_true", help="desactive le suivi MLflow")
    args = parser.parse_args()

    tracker = Tracker(enabled=not args.no_mlflow)
    tracker.setup()

    print("Construction / chargement du dataset de features...")
    X, y, fixed_frames = build_dataset()
    print(f"Repartition classes -> Normal: {(y == 0).sum()} | Abnormal: {(y == 1).sum()}\n")

    with tracker.run("svm_benchmark"):
        tracker.params(
            {
                "n_samples": len(y),
                "n_normal": int((y == 0).sum()),
                "n_abnormal": int((y == 1).sum()),
                "n_features": X.shape[1],
                "feature_type": "mel_spectrogram_flatten",
                "sample_rate": SR,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "n_mels": N_MELS,
                "fixed_frames": fixed_frames,
                "n_folds": N_FOLDS,
                "random_state": RANDOM_STATE,
            }
        )

        all_results = []
        for kernel in KERNELS:
            print(f"\n{'=' * 50}\nSVM - noyau {kernel.upper()}\n{'=' * 50}")
            with tracker.run(f"svm_{kernel}", nested=True):
                tracker.params(
                    {
                        "kernel": kernel,
                        "class_weight": "balanced",
                        "scaler": "StandardScaler (fit sur le train de chaque fold)",
                        "cv": f"StratifiedKFold({N_FOLDS})",
                    }
                )
                t0 = time.perf_counter()
                kernel_results = run_kfold_svm(X, y, kernel)
                duration = time.perf_counter() - t0

                # Les 5 metriques, une valeur par fold (step = numero du fold).
                for r in kernel_results:
                    tracker.metrics({m: float(r[m]) for m in LOGGED}, step=r["fold"])
                # Moyenne + ecart-type sur les folds.
                tracker.metrics(
                    {f"mean_{m}": float(np.mean([r[m] for r in kernel_results])) for m in LOGGED}
                    | {f"std_{m}": float(np.std([r[m] for r in kernel_results])) for m in LOGGED}
                    | {"cv_duration_seconds": duration}
                )
            all_results.extend(kernel_results)

        df = summarize_results(all_results)
        cm_path = plot_confusion_matrices(all_results)
        cmp_path = plot_kernel_comparison(df)

        csv_path = OUTPUT_DIR / "cv_results.csv"
        df[["kernel", "fold", "accuracy", "recall", "precision", "f1", "fit_seconds"]].rename(
            columns={
                "recall": "abnormal_recall",
                "precision": "abnormal_precision",
                "f1": "f1_score",
                "fit_seconds": "training_time_seconds",
            }
        ).to_csv(csv_path, index=False)
        for p in (cm_path, cmp_path, csv_path):
            tracker.artifact(p)

        # Critere de l'enonce : modele maximisant le Recall sur la classe pathologique.
        means = df.groupby("kernel")[["accuracy", "recall", "precision", "f1", "fit_seconds"]].mean()
        best_kernel = means["recall"].idxmax()
        print(f"\nMeilleur noyau selon le recall moyen : {best_kernel} ({means.loc[best_kernel, 'recall']:.3f})")
        tracker.params({"best_kernel": best_kernel, "selection_criterion": "mean_recall (classe abnormal)"})
        tracker.tags({"stage": "benchmark", "model_family": "svm"})

        # Resume parent : les 5 metriques moyennes par noyau + meilleur recall.
        tracker.metrics(
            {f"{k}_mean_{m}": float(means.loc[k, m]) for k in means.index for m in ["accuracy", "recall", "precision", "f1"]}
            | {f"{k}_mean_training_time_seconds": float(means.loc[k, "fit_seconds"]) for k in means.index}
            | {"best_mean_abnormal_recall": float(means.loc[best_kernel, "recall"])}
        )

        save_final_model(
            X, y, best_kernel, fixed_frames,
            cv_means=means.loc[best_kernel].to_dict(),
            tracker=tracker,
        )

    if tracker.enabled:
        print(f"\nResultats MLflow : {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()