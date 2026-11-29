"""Algorithme n°5 : Transformer-CNN (Conformer léger) pour spectrogrammes Mel.

Architecture hybride CNN + attention multi-tête sur spectrogrammes Mel 2D :
  Input (n_mels, fixed_frames, 1)
  → 2×[Conv2D(3×3, same) → BatchNorm → ReLU → MaxPool(2)]  filtres 32 / 64
  → Reshape (séquence de patchs) → LayerNorm
  → MultiHeadAttention(2 têtes, dim_clé=32) + résidu → LayerNorm
  → GlobalAveragePooling1D → Dropout(0.3)
  → Dense(2, softmax)

Choix du Conformer léger :
  Un Transformer pur (type AST) nécessite des centaines de patchs et beaucoup
  de données. L'approche Conformer combine la localité du CNN (extraction de
  motifs temps-fréquence) avec l'attention globale (pondération des segments
  temporels importants du signal cardiaque). C'est un bon compromis pour un
  petit dataset PCG (~600 fichiers) sans GPU dédié.

MLflow conventions (5 métriques) :
  accuracy, abnormal_recall, abnormal_precision, f1_score, training_time_seconds

Sélection du seuil : max F1 s.t. abnormal_recall >= 0.85 (fallback : max recall).
Validation croisée : StratifiedKFold(3, shuffle=True, random_state=42).
Meilleur fold : max F1 parmi les folds avec recall >= 0.85, sinon max recall.

Augmentation (train uniquement, seed=42+fold, p=0.5 chaque) :
  shift ±10 frames (zero-fill), bruit std=0.01,
  masque fréquentiel ≤8 bins, masque temporel ≤6 frames

Visualisations : audio_engine/outputs/figures/transformer_cnn_training_fold{k}.png
  Subplot 1 : train/val loss vs epoch
  Subplot 2 : val abnormal recall + val F1 vs epoch

Modèle du meilleur fold : models/transformer_cnn/best_model.keras
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.tensorflow
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

from features import N_MELS, SR, compute_fixed_frames, extract_mel_feature

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
LABELS = ("normal", "abnormal")
RANDOM_STATE = 42
N_SPLITS = 3
RECALL_THRESHOLD = 0.85
THR_GRID = np.arange(0.10, 0.9001, 0.05)

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-transformer-cnn"

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"
DEFAULT_OUTPUT  = Path(__file__).resolve().parent / "models" / "transformer_cnn"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "outputs" / "transformer_cnn_results.csv"
FIGURES_DIR     = Path(__file__).resolve().parent / "outputs" / "figures"


# ---------------------------------------------------------------------------
# Chargement du dataset (spectrogrammes Mel 2D)
# ---------------------------------------------------------------------------
def collect_files(dataset_dir: Path) -> tuple[list[Path], np.ndarray]:
    files: list[Path] = []
    file_labels: list[int] = []
    for label_index, label in enumerate(LABELS):
        label_files = sorted((dataset_dir / label).glob("*.wav"))
        files.extend(label_files)
        file_labels.extend([label_index] * len(label_files))
    if not files or len(set(file_labels)) != len(LABELS):
        raise ValueError("Le dataset doit contenir des fichiers dans 'normal' et 'abnormal'.")
    return files, np.asarray(file_labels, dtype=np.int64)


def build_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Charge tous les spectrogrammes Mel sous forme (N, n_mels, fixed_frames, 1) float32."""
    files, labels = collect_files(dataset_dir)
    fixed_frames = compute_fixed_frames(files)
    features: list[np.ndarray] = []
    valid_labels: list[int] = []
    for file_path, label in zip(files, labels):
        try:
            flat, _ = extract_mel_feature(file_path, fixed_frames)
            feat_2d = flat.reshape(N_MELS, fixed_frames, 1)
        except Exception as exc:
            print(f"Fichier ignoré {file_path}: {exc}")
            continue
        features.append(feat_2d)
        valid_labels.append(int(label))
    if not features or len(set(valid_labels)) != len(LABELS):
        raise ValueError("Pas assez de données valides pour les deux classes.")
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(valid_labels, dtype=np.int64),
        fixed_frames,
    )


# ---------------------------------------------------------------------------
# Augmentation (NumPy, appliquée avant l'entraînement Keras)
# ---------------------------------------------------------------------------
def augment_sample(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation d'un spectrogramme (n_mels, frames, 1).

    p=0.5 chaque : décalage temporel ±10 frames, bruit std=0.01,
                    masque fréquentiel ≤8, masque temporel ≤6.
    """
    x = x.copy()

    # Décalage temporel (zero-fill)
    if rng.random() < 0.5:
        shift = int(rng.integers(-10, 11))
        x = np.roll(x, shift, axis=1)
        if shift > 0:
            x[:, :shift, :] = 0.0
        elif shift < 0:
            x[:, shift:, :] = 0.0

    # Bruit additif
    if rng.random() < 0.5:
        x = x + 0.01 * rng.standard_normal(x.shape).astype(np.float32)

    # Masque fréquentiel (axe mel)
    if rng.random() < 0.5:
        width = int(rng.integers(1, 9))
        start = int(rng.integers(0, max(1, x.shape[0] - width)))
        x[start:start + width, :, :] = 0.0

    # Masque temporel (axe frames)
    if rng.random() < 0.5:
        width = int(rng.integers(1, 7))
        start = int(rng.integers(0, max(1, x.shape[1] - width)))
        x[:, start:start + width, :] = 0.0

    return x


def augment_batch(X: np.ndarray, seed: int) -> np.ndarray:
    """Produit des copies augmentées concaténées à l'original."""
    rng = np.random.default_rng(seed)
    augmented = np.stack([augment_sample(x, rng) for x in X], axis=0)
    return np.concatenate([X, augmented], axis=0)


# ---------------------------------------------------------------------------
# Architecture Conformer léger (Keras)
# ---------------------------------------------------------------------------
def build_model(n_mels: int, fixed_frames: int) -> keras.Model:
    """Construit le modèle hybride CNN + MultiHeadAttention.

    Les deux blocs convolutifs extraient des caractéristiques locales
    temps-fréquence. Le feature map est ensuite aplati en une séquence
    de patchs pour le module d'attention qui capture les dépendances
    globales le long de l'axe temporel.
    """
    inputs = keras.Input(shape=(n_mels, fixed_frames, 1), name="mel_input")

    # --- Bloc convolutif 1 ---
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # --- Bloc convolutif 2 ---
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # --- Reshape en séquence de patchs pour l'attention ---
    # Après 2×MaxPool(2) : spatial = (n_mels//4, fixed_frames//4)
    # On fusionne la dimension mel dans les canaux :
    #   shape = (batch, n_mels//4, fixed_frames//4, 64)
    #   → reshape = (batch, fixed_frames//4, n_mels//4 * 64)
    # Chaque pas temporel (fixed_frames//4) est un token dont la
    # dimension = n_mels//4 * 64.
    spatial_h = n_mels // 4
    spatial_w = fixed_frames // 4
    embed_dim = spatial_h * 64

    # Permuter pour mettre l'axe temporel en position 1 : (batch, W, H, C)
    x = layers.Permute((2, 1, 3), name="permute")(x)
    x = layers.Reshape((spatial_w, embed_dim), name="seq_reshape")(x)

    # --- Module d'attention (Conformer-style) ---
    x = layers.LayerNormalization(name="ln_pre_attn")(x)
    attn_output = layers.MultiHeadAttention(
        num_heads=2,
        key_dim=32,
        dropout=0.1,
        name="mha",
    )(x, x)
    x = layers.Add(name="residual")([x, attn_output])
    x = layers.LayerNormalization(name="ln_post_attn")(x)

    # --- Tête de classification ---
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(2, activation="softmax", name="classifier")(x)

    model = keras.Model(inputs, outputs, name="transformer_cnn_pcg")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Callback pour les métriques de validation par epoch
# ---------------------------------------------------------------------------
class PerEpochValMetrics(keras.callbacks.Callback):
    """Calcule val abnormal_recall et val f1_score après chaque epoch."""

    def __init__(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.val_recalls: list[float] = []
        self.val_f1s: list[float] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        proba = self.model.predict(self.X_val, verbose=0)
        preds = np.argmax(proba, axis=1)
        rec = float(recall_score(self.y_val, preds, pos_label=1, zero_division=0))
        f1  = float(f1_score(self.y_val, preds, pos_label=1, zero_division=0))
        self.val_recalls.append(rec)
        self.val_f1s.append(f1)
        if logs is not None:
            logs["val_abnormal_recall"] = rec
            logs["val_f1_score"] = f1


# ---------------------------------------------------------------------------
# Métriques et seuil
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
    """Retourne (meilleur_seuil, meilleures_métriques, données_sweep).

    Règle : max F1 s.t. recall >= 0.85 ; fallback : max recall.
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
            "Avertissement : aucun seuil n'atteint abnormal_recall >= 0.85 ; "
            "repli sur max recall."
        )
        thr, best_m = max(all_candidates, key=lambda c: (c[1]["abnormal_recall"], c[1]["f1_score"]))

    return float(thr), best_m, sweep


def select_best_fold(fold_records: list[dict]) -> dict:
    constrained = [r for r in fold_records if r["metrics"]["abnormal_recall"] >= RECALL_THRESHOLD]
    pool = constrained if constrained else fold_records
    return max(pool, key=lambda r: (r["metrics"]["f1_score"], r["metrics"]["abnormal_recall"]))


# ---------------------------------------------------------------------------
# Visualisation (courbe d'entraînement par fold)
# ---------------------------------------------------------------------------
def plot_training_fold(
    fold_num: int,
    history: keras.callbacks.History,
    val_recalls: list[float],
    val_f1s: list[float],
) -> Path:
    """Sauvegarde une figure à 2 sous-graphiques pour le fold k."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_loss = history.history.get("loss", [])
    val_loss   = history.history.get("val_loss", [])
    epochs_range = list(range(1, len(train_loss) + 1))

    fig, (ax_loss, ax_metrics) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Transformer-CNN — Training fold {fold_num}", fontsize=12)

    # Subplot 1 : courbes de perte
    ax_loss.plot(epochs_range, train_loss, label="Train loss")
    ax_loss.plot(epochs_range, val_loss,   label="Val loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss vs Epoch")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    # Subplot 2 : val abnormal recall + val F1
    n_epochs_metrics = len(val_recalls)
    metric_epochs = list(range(1, n_epochs_metrics + 1))
    ax_metrics.plot(metric_epochs, val_recalls, "o-", label="Val abnormal recall")
    ax_metrics.plot(metric_epochs, val_f1s,     "s--", label="Val F1")
    ax_metrics.axhline(RECALL_THRESHOLD, linestyle=":", color="red", alpha=0.7, label="recall≥0.85")
    ax_metrics.set_xlabel("Epoch")
    ax_metrics.set_ylabel("Score")
    ax_metrics.set_title("Val Recall + Val F1 vs Epoch")
    ax_metrics.legend()
    ax_metrics.grid(alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / f"transformer_cnn_training_fold{fold_num}.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Figure : {out}")
    return out


# ---------------------------------------------------------------------------
# Entraînement K-fold
# ---------------------------------------------------------------------------
def train_kfold(
    X: np.ndarray,
    y: np.ndarray,
    fixed_frames: int,
    *,
    output_dir: Path,
    results_path: Path,
    epochs: int,
    batch_size: int,
    patience: int,
    tracker,
) -> tuple[dict, dict, list[dict]]:
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_records: list[dict] = []

    for fold_number, (train_index, val_index) in enumerate(splitter.split(X, y), start=1):
        tf.keras.utils.set_random_seed(RANDOM_STATE)

        X_train_raw, X_val = X[train_index], X[val_index]
        y_train_raw, y_val = y[train_index], y[val_index]

        # Augmentation du train uniquement (seed = 42 + fold)
        aug_seed = RANDOM_STATE + fold_number
        X_train_aug = augment_batch(X_train_raw, seed=aug_seed)
        y_train_aug = np.concatenate([y_train_raw, y_train_raw], axis=0)

        # Poids de classe
        classes = np.array([0, 1])
        cw_values = compute_class_weight("balanced", classes=classes, y=y_train_aug)
        class_weight = {int(c): float(w) for c, w in zip(classes, cw_values)}

        model = build_model(N_MELS, fixed_frames)

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
        val_metrics_cb = PerEpochValMetrics(X_val, y_val)

        t0 = time.perf_counter()
        history = model.fit(
            X_train_aug,
            y_train_aug,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=[early_stop, val_metrics_cb],
            verbose=0,
        )
        fit_seconds = time.perf_counter() - t0

        proba = model.predict(X_val, verbose=0)
        thr, tuned_m, sweep = tune_threshold(proba, y_val)
        tuned_m["training_time_seconds"] = float(fit_seconds)

        argmax_preds = np.argmax(proba, axis=1)
        argmax_m = classification_metrics(y_val, argmax_preds)
        argmax_m["training_time_seconds"] = float(fit_seconds)

        record = {
            "fold": fold_number,
            "threshold": float(thr),
            "training_time_seconds": float(fit_seconds),
            "metrics": tuned_m,
            "metrics_argmax": argmax_m,
            "n_epochs": len(history.history["loss"]),
            "_model": model,
        }
        fold_records.append(record)

        fig_path = plot_training_fold(
            fold_number,
            history,
            val_metrics_cb.val_recalls,
            val_metrics_cb.val_f1s,
        )
        if tracker.enabled:
            mlflow.log_artifact(str(fig_path))

        # Métriques par fold dans MLflow (step = numéro de fold)
        metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision",
                       "f1_score", "training_time_seconds"]
        if tracker.enabled:
            mlflow.log_metrics({k: tuned_m[k] for k in metric_keys}, step=fold_number)
            for ep_idx, (rec, f1_val) in enumerate(
                zip(val_metrics_cb.val_recalls, val_metrics_cb.val_f1s), start=1
            ):
                mlflow.log_metrics(
                    {
                        f"fold{fold_number}_val_abnormal_recall": rec,
                        f"fold{fold_number}_val_f1": f1_val,
                        f"fold{fold_number}_train_loss": history.history["loss"][ep_idx - 1],
                        f"fold{fold_number}_val_loss": history.history["val_loss"][ep_idx - 1],
                    },
                    step=ep_idx,
                )

        print(
            f"Fold {fold_number}/{N_SPLITS} [thr={thr:.2f}, {record['n_epochs']} epochs]: "
            f"accuracy={tuned_m['accuracy']:.4f}  "
            f"abnormal_recall={tuned_m['abnormal_recall']:.4f}  "
            f"f1_score={tuned_m['f1_score']:.4f}  "
            f"training_time_seconds={fit_seconds:.1f}s  "
            f"[argmax f1={argmax_m['f1_score']:.4f}]"
        )

    # --- Résumé ---
    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision",
                   "f1_score", "training_time_seconds"]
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

    # --- Sauvegarde du modèle du meilleur fold (.keras) ---
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = output_dir / "best_model.keras"
    best_fold["_model"].save(best_model_path)
    print(f"Modèle du meilleur fold sauvegardé : {best_model_path}")

    # --- metadata.json ---
    per_fold_table = [
        {
            "fold": r["fold"],
            "threshold": r["threshold"],
            "n_epochs": r["n_epochs"],
            **{k: r["metrics"][k] for k in metric_keys},
        }
        for r in fold_records
    ]
    metadata = {
        "model_name": "transformer_cnn",
        "feature_type": "mel_spectrogram_2d",
        "sample_rate": SR,
        "n_mels": N_MELS,
        "fixed_frames": int(fold_records[0]["_model"].input_shape[2]
                            if fold_records else 0),
        "classes": list(LABELS),
        "cv": f"StratifiedKFold({N_SPLITS}, shuffle=True, seed={RANDOM_STATE})",
        "architecture": "2×Conv2D-BN-ReLU-MaxPool + MHA(2h,dk=32) + GAP + Dropout(0.3) + Dense(2,softmax)",
        "best_fold": best_fold["fold"],
        "best_threshold": best_fold["threshold"],
        "per_fold_table": per_fold_table,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    # --- CSV (lignes : mean, best_fold) ---
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["kind", *metric_keys])
        writer.writeheader()
        writer.writerow({"kind": "mean", **mean_metrics})
        writer.writerow({"kind": "best_fold", **{k: best_fold["metrics"][k] for k in metric_keys}})

    # --- MLflow : mean metrics, stds, best_fold param, metadata artifact, register+alias ---
    if tracker.enabled:
        mlflow.log_metrics(mean_metrics)
        mlflow.log_metrics({f"{k}_std": std_metrics[k] for k in metric_keys})
        mlflow.log_param("best_fold", best_fold["fold"])
        mlflow.log_param("best_threshold", best_fold["threshold"])
        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(best_model_path))

        mlflow.tensorflow.log_model(
            best_fold["_model"],
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        client = MlflowClient()
        active_run = mlflow.active_run()
        versions = client.search_model_versions(f"run_id = '{active_run.info.run_id}'")
        version = max(int(item.version) for item in versions)
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", str(version))
        print(f"Model Registry : {REGISTERED_MODEL_NAME} v{version} (alias 'champion')")

    # Nettoyage des références modèle avant le retour
    for r in fold_records:
        del r["_model"]

    return mean_metrics, best_fold, fold_records


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transformer-CNN (Conformer léger) — entraînement PCG (Keras)"
    )
    parser.add_argument("--dataset",    type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output",     type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results",    type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--epochs",     type=int,  default=50)
    parser.add_argument("--batch-size", type=int,  default=32)
    parser.add_argument("--patience",   type=int,  default=10)
    parser.add_argument("--no-mlflow",  action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size et patience doivent être positifs")

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    tracker_enabled = not args.no_mlflow
    if tracker_enabled:
        try:
            urllib.request.urlopen(f"{MLFLOW_TRACKING_URI}/health", timeout=5)
        except Exception as exc:
            raise SystemExit(
                f"MLflow injoignable sur {MLFLOW_TRACKING_URI} : {exc}\n"
                "Utilisez --no-mlflow pour ignorer le tracking."
            )
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    class Tracker:
        enabled = tracker_enabled

    X, y, fixed_frames = build_dataset(args.dataset)
    print(
        f"Dataset : {X.shape[0]} échantillons, shape={X.shape[1:]}, "
        f"fixed_frames={fixed_frames}, "
        f"Normal={int((y==0).sum())} Abnormal={int((y==1).sum())}"
    )

    run_ctx = (
        mlflow.start_run(run_name="transformer_cnn_kfold") if tracker_enabled else nullcontext()
    )
    with run_ctx:
        if tracker_enabled:
            mlflow.log_params({
                "model_family": "transformer_cnn",
                "architecture": (
                    "2×Conv2D-BN-ReLU-MaxPool + MHA(2h,dk=32) "
                    "+ GAP + Dropout(0.3) + Dense(2,softmax)"
                ),
                "augmentation": "shift±10,noise0.01,freqmask≤8,timemask≤6 (p=0.5 each)",
                "optimizer": "Adam(lr=5e-4,weight_decay=1e-4)",
                "dropout": 0.3,
                "sample_rate": SR,
                "n_mels": N_MELS,
                "fixed_frames": fixed_frames,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "patience": args.patience,
                "cv": f"StratifiedKFold({N_SPLITS}, shuffle=True, seed={RANDOM_STATE})",
                "random_state": RANDOM_STATE,
                "attention_heads": 2,
                "key_dim": 32,
            })

        mean_metrics, best_fold, fold_records = train_kfold(
            X, y, fixed_frames,
            output_dir=args.output,
            results_path=args.results,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            tracker=Tracker(),
        )

    metric_keys = ["accuracy", "abnormal_recall", "abnormal_precision",
                   "f1_score", "training_time_seconds"]
    print(
        f"\nMEAN sur {N_SPLITS} folds : "
        + "  ".join(f"{k}={mean_metrics[k]:.4f}" for k in metric_keys)
    )
    print(
        f"BEST fold {best_fold['fold']} : "
        + "  ".join(f"{k}={best_fold['metrics'][k]:.4f}" for k in metric_keys)
    )


if __name__ == "__main__":
    main()
