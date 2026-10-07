import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from features import compute_fixed_frames, extract_mel_feature

# Configuration
HERE = Path(__file__).parent
DATASET_DIR = HERE.parent / "api" / "ourdataset" / "train"  
FEATURES_CACHE = HERE / "mel_features.pkl"
OUTPUT_DIR = HERE / "outputs"

N_FOLDS = 3
RANDOM_STATE = 1
KERNELS = ["linear", "rbf"]

# Construction du dataset de features (avec cache)
def collect_files() -> list[tuple[Path, int]]:
    """Liste tous les .wav avec leur label (0=normal, 1=abnormal)."""
    normal_files = sorted((DATASET_DIR / "normal").glob("*.wav"))
    abnormal_files = sorted((DATASET_DIR / "abnormal").glob("*.wav"))
    print(f"Fichiers trouves -> normal: {len(normal_files)} abnormal: {len(abnormal_files)}")
    return [(fp, 0) for fp in normal_files] + [(fp, 1) for fp in abnormal_files]


def build_dataset() -> tuple[np.ndarray, np.ndarray, int]:
    """Extrait les features Mel pour tout le dataset (une seule fois, mise en cache sur disque)."""
    if FEATURES_CACHE.exists():
        print(f"Chargement des features existantes: {FEATURES_CACHE}")
        with open(FEATURES_CACHE, "rb") as f:
            cache = pickle.load(f)
        return cache["X"], cache["y"], cache["fixed_frames"]

    files = collect_files()

    print("\nEtape 1/2 : analyse des durees pour fixer une longueur commune (sur TOUT le dataset)...")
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

    with open(FEATURES_CACHE, "wb") as f:
        pickle.dump({"X": X, "y": y, "fixed_frames": fixed_frames}, f)

    return X, y, fixed_frames

# Validation croisee a 3 folds (en memoire, pas de copie de fichiers)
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
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(
            y_test, y_pred, target_names=["normal", "abnormal"], output_dict=True, zero_division=0
        )

        metrics = {
            "kernel": kernel,
            "fold": fold_num,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "macro_precision": report["macro avg"]["precision"],
            "confusion_matrix": cm,
        }
        fold_results.append(metrics)

        print(
            f"[{kernel.upper()}] Fold{fold_num}: "
            f"train={metrics['n_train']} test={metrics['n_test']} | "
            f"accuracy={metrics['accuracy']:.3f} "
            f"precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} "
            f"f1={metrics['f1']:.3f} "
            f"macro_precision={metrics['macro_precision']:.3f}"
        )
        print("Matrice de confusion:\n", cm, "\n")

    return fold_results

# Resume (table + graphiques)
def summarize_results(all_results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion_matrix"} for r in all_results])
    print("\n=== Resultats detailles par fold ===")
    print(df.to_string(index=False))

    print("\n=== Moyennes par noyau (sur les 3 folds) ===")
    means = df.groupby("kernel")[["accuracy", "precision", "recall", "f1", "macro_precision"]].mean()
    print(means.round(3).to_string())

    return df


def plot_confusion_matrices(all_results: list[dict]) -> None:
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


def plot_kernel_comparison(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    means = df.groupby("kernel")[["accuracy", "precision", "recall", "f1", "macro_precision"]].mean()

    ax = means.plot(kind="bar", ylim=(0, 1), figsize=(9, 5), rot=0)
    ax.set_title("Comparaison SVM Linear vs RBF (moyenne sur 3 folds)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = OUTPUT_DIR / "kernel_comparison_3folds.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Figure sauvegardee : {out_path}")

# Entrainement final (meilleur noyau, sur 100% des donnees) + sauvegarde
def save_final_model(X: np.ndarray, y: np.ndarray, best_kernel: str, fixed_frames: int) -> None:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base_model = SVC(kernel=best_kernel, class_weight="balanced")
    model = CalibratedClassifierCV(base_model, ensemble=False)
    model.fit(X_scaled, y)

    with open(HERE / "svm_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(HERE / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "model_name": "svm",
        "kernel": best_kernel,
        "feature_type": "mel_spectrogram_flatten",
        "fixed_frames": fixed_frames,
    }
    with open(HERE / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModele final ({best_kernel}), scaler et metadata.json sauvegardes dans {HERE}/")

# Point d'entree
def main() -> None:
    print("Construction / chargement du dataset de features...")
    X, y, fixed_frames = build_dataset()
    print(f"Repartition classes -> Normal: {(y == 0).sum()} | Abnormal: {(y == 1).sum()}\n")

    all_results = []
    for kernel in KERNELS:
        print(f"\n{'=' * 50}\nSVM - noyau {kernel.upper()}\n{'=' * 50}")
        all_results.extend(run_kfold_svm(X, y, kernel))

    df = summarize_results(all_results)
    plot_confusion_matrices(all_results)
    plot_kernel_comparison(df)

    means = df.groupby("kernel")["recall"].mean()
    best_kernel = means.idxmax()
    print(f"\nMeilleur noyau selon le recall moyen : {best_kernel} ({means[best_kernel]:.3f})")

    save_final_model(X, y, best_kernel, fixed_frames)


if __name__ == "__main__":
    main()