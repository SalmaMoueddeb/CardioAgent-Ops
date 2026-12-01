"""Export et validation du modèle champion SVM-RBF au format ONNX.

Produit  : models/onnx/cardio_model.onnx
Validation : compare les probabilités sklearn ↔ ONNX sur 20 échantillons.

Usage :
    python export_onnx.py                 # export + log dans MLflow champion
    python export_onnx.py --no-mlflow     # export seul, sans MLflow
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline

from features import extract_mel_feature

# ───────────────────────── Chemins ────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "svm"
DATASET_DIR = HERE.parent / "api" / "ourdataset" / "train"
OUTPUT_PATH = HERE / "models" / "onnx" / "cardio_model.onnx"
METADATA_PATH = MODEL_DIR / "metadata.json"
MODEL_PATH = MODEL_DIR / "model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "cardio-svm"

# Tolérance maximale acceptée entre les probabilités sklearn et ONNX
MAX_DIFF_TOLERANCE = 1e-5


# ───────────────────────── Chargement ─────────────────────────────────────────
def load_artifacts() -> tuple[Pipeline, dict]:
    """Charge le modèle SVM, le scaler et les métadonnées depuis le disque."""
    for path in (MODEL_PATH, SCALER_PATH, METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Artefact SVM introuvable : {path}")

    with MODEL_PATH.open("rb") as handle:
        model = pickle.load(handle)
    with SCALER_PATH.open("rb") as handle:
        scaler = pickle.load(handle)
    metadata = json.loads(METADATA_PATH.read_text())

    if metadata.get("feature_type") != "mel_spectrogram_flatten":
        raise ValueError(
            "Configuration de features incompatible : "
            f"{metadata.get('feature_type')!r}, Mel spectrogram aplati attendu."
        )
    if not isinstance(metadata.get("fixed_frames"), int):
        raise ValueError("metadata.json doit définir fixed_frames comme un entier.")

    return Pipeline([("scaler", scaler), ("svm", model)]), metadata


# ───────────────────────── Échantillons de validation ─────────────────────────
def load_validation_samples(
    fixed_frames: int, count: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Charge *count* fichiers (moitié normal, moitié abnormal) pour validation."""
    normal_dir = DATASET_DIR / "normal"
    abnormal_dir = DATASET_DIR / "abnormal"
    if not normal_dir.exists() or not abnormal_dir.exists():
        raise FileNotFoundError(
            f"Dossiers de dataset introuvables : {DATASET_DIR}/{{normal,abnormal}}"
        )

    files = [
        *sorted(normal_dir.glob("*.wav"))[: count // 2],
        *sorted(abnormal_dir.glob("*.wav"))[: count // 2],
    ]
    if len(files) < count:
        print(
            f"⚠  Seulement {len(files)} fichiers trouvés sur {count} demandés "
            f"— validation partielle."
        )
    if len(files) == 0:
        raise ValueError("Aucun fichier WAV trouvé dans le dataset de validation.")

    features: list[np.ndarray] = []
    labels: list[int] = []
    for path in files:
        feature, _ = extract_mel_feature(path, fixed_frames)
        features.append(feature)
        labels.append(0 if path.parent.name == "normal" else 1)

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


# ───────────────────────── Conversion + validation ────────────────────────────
def convert_and_validate(
    pipeline: Pipeline,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
) -> tuple[Path, float, float]:
    """Convertit le pipeline sklearn → ONNX et compare les sorties.

    Retourne (chemin_onnx, max_diff_probas, accuracy_onnx).
    """
    n_features = validation_features.shape[1]
    initial_types = [("input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_types,
        options={id(pipeline["svm"]): {"zipmap": False}},
        target_opset=17,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_bytes(onnx_model.SerializeToString())

    # --- Validation ONNX Runtime ---
    session = onnxruntime.InferenceSession(
        str(OUTPUT_PATH),
        providers=["CPUExecutionProvider"],
    )
    onnx_outputs = session.run(
        None, {"input": validation_features.astype(np.float32)}
    )
    if len(onnx_outputs) < 2:
        raise RuntimeError(
            "Le modèle ONNX ne fournit pas les probabilités attendues."
        )

    sklearn_probabilities = pipeline.predict_proba(validation_features)
    onnx_probabilities = np.asarray(onnx_outputs[1])

    if onnx_probabilities.shape != sklearn_probabilities.shape:
        raise RuntimeError(
            "Dimensions de probabilités incompatibles : "
            f"sklearn={sklearn_probabilities.shape}, onnx={onnx_probabilities.shape}"
        )

    max_probability_diff = float(
        np.max(np.abs(sklearn_probabilities - onnx_probabilities))
    )

    # Accuracy ONNX (sur les échantillons de validation)
    onnx_predictions = np.argmax(onnx_probabilities, axis=1)
    accuracy_onnx = float(np.mean(onnx_predictions == validation_labels))

    return OUTPUT_PATH, max_probability_diff, accuracy_onnx


# ───────────────────────── Log MLflow ─────────────────────────────────────────
def log_as_champion_artifact(path: Path) -> None:
    """Attache l'artefact ONNX au run MLflow du modèle champion."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME, "champion"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Impossible de trouver l'alias champion pour {REGISTERED_MODEL_NAME}."
        ) from exc
    if not champion.run_id:
        raise RuntimeError(
            "La version champion ne référence aucun run MLflow."
        )

    with mlflow.start_run(run_id=champion.run_id):
        mlflow.log_artifact(str(path), artifact_path="onnx")
    print(f"✓ Artefact ONNX ajouté au run champion : {champion.run_id}")


# ───────────────────────── Point d'entrée ─────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export du modèle champion SVM-RBF au format ONNX."
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Désactive le log de l'artefact dans MLflow.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  EXPORT ONNX — Modèle champion SVM-RBF")
    print("=" * 60)

    # 1. Chargement des artefacts SVM
    print("\n[1/3] Chargement des artefacts SVM…")
    pipeline, metadata = load_artifacts()
    fixed_frames = metadata["fixed_frames"]
    print(f"      Kernel        : {metadata.get('kernel', '?')}")
    print(f"      Feature type  : {metadata['feature_type']}")
    print(f"      Fixed frames  : {fixed_frames}")
    print(f"      N° features   : {fixed_frames * 128}")

    # 2. Conversion + validation
    print("\n[2/3] Conversion sklearn → ONNX + validation…")
    validation_features, validation_labels = load_validation_samples(fixed_frames)
    output_path, max_diff, accuracy = convert_and_validate(
        pipeline, validation_features, validation_labels
    )
    print(f"      ONNX sauvegardé  : {output_path}")
    print(f"      Taille fichier   : {output_path.stat().st_size / 1024:.1f} Ko")
    print(f"      Max diff probas  : {max_diff:.2e}")
    print(f"      Accuracy ONNX    : {accuracy:.2%} ({len(validation_labels)} échantillons)")

    if max_diff > MAX_DIFF_TOLERANCE:
        print(
            f"\n⚠  Écart de probabilités supérieur à la tolérance "
            f"({max_diff:.2e} > {MAX_DIFF_TOLERANCE:.0e}). "
            f"Le fichier ONNX est quand même sauvegardé."
        )

    # 3. Log MLflow (optionnel)
    if args.no_mlflow:
        print("\n[3/3] Log MLflow désactivé (--no-mlflow).")
    else:
        print("\n[3/3] Enregistrement dans MLflow…")
        try:
            log_as_champion_artifact(output_path)
        except Exception as exc:
            print(f"⚠  Log MLflow échoué : {exc}")
            print("   L'export ONNX reste valide sur le disque.")

    print("\n" + "=" * 60)
    print("  ✓ EXPORT TERMINÉ")
    print("=" * 60)


if __name__ == "__main__":
    main()
