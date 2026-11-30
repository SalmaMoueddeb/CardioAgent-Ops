import io
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import onnxruntime
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, field_validator
from torch import nn
from torchvision.models import resnet18

from features import (
    N_MELS,
    SR,
    _fix_waveform_length,
    extract_mel_features,
    extract_mfcc_features,
)

MODEL_DIR = Path(__file__).resolve().parent.parent
LABELS = ("normal", "abnormal")
ModelName = Literal["svm", "decision_tree"]
MODEL_ORDER = ("svm", "decision_tree", "onnx", "cnn", "cnn_transfer", "transformer_cnn")

app = FastAPI(title="CardioAgent-Ops - audio-engine")

_models: dict[str, dict] = {}
_load_errors: dict[str, str] = {}


class CustomCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def _build_transfer_model() -> nn.Module:
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
    model.fc = nn.Linear(512, 2)
    return model


class PredictionResponse(BaseModel):
    label: Literal["normal", "abnormal"]
    confidence: float = Field(ge=0, le=1)
    model_used: str
    probabilities: dict[Literal["normal", "abnormal"], float]
    duration_seconds: float = Field(gt=0)
    sample_rate: int = Field(gt=0)

    @field_validator("probabilities")
    @classmethod
    def probabilities_are_valid(cls, value):
        if abs(sum(value.values()) - 1.0) > 0.01:
            raise ValueError("Les probabilites doivent sommer a 1.")
        return value


def _record_load_error(name: str, message: str) -> None:
    _load_errors[name] = message


def _load_pickle_entry(name: str, model_path: Path, metadata_path: Path, scaler_path: Path | None) -> None:
    if not model_path.exists() or not metadata_path.exists():
        _record_load_error(name, "artefact manquant")
        return
    try:
        with model_path.open("rb") as handle:
            model = pickle.load(handle)
        scaler = None
        if scaler_path is not None:
            if not scaler_path.exists():
                _record_load_error(name, "scaler manquant")
                return
            with scaler_path.open("rb") as handle:
                scaler = pickle.load(handle)
        metadata = json.loads(metadata_path.read_text())
        _models[name] = {
            "kind": "sklearn",
            "model": model,
            "scaler": scaler,
            "metadata": metadata,
        }
    except Exception as exc:
        _record_load_error(name, f"chargement impossible: {exc}")


def _load_torch_entry(name: str, model_path: Path, metadata_path: Path, model: nn.Module) -> None:
    if not model_path.exists() or not metadata_path.exists():
        _record_load_error(name, "artefact manquant")
        return
    try:
        with metadata_path.open() as handle:
            metadata = json.load(handle)
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        _models[name] = {
            "kind": "torch",
            "model": model,
            "metadata": metadata,
        }
    except Exception as exc:
        _record_load_error(name, f"chargement impossible: {exc}")


def _load_keras_entry(name: str, model_path: Path, metadata_path: Path) -> None:
    """Charge un modèle Keras (.keras) avec ses métadonnées."""
    if not model_path.exists() or not metadata_path.exists():
        _record_load_error(name, "artefact manquant")
        return
    try:
        import tensorflow as tf
        with metadata_path.open() as handle:
            metadata = json.load(handle)
        model = tf.keras.models.load_model(model_path)
        _models[name] = {
            "kind": "keras",
            "model": model,
            "metadata": metadata,
        }
    except Exception as exc:
        _record_load_error(name, f"chargement impossible: {exc}")


@app.on_event("startup")
def load_artifacts() -> None:
    """Charge tous les artefacts disponibles une seule fois au demarrage."""
    _models.clear()
    _load_errors.clear()

    _load_pickle_entry(
        "svm",
        MODEL_DIR / "models" / "svm" / "model.pkl",
        MODEL_DIR / "models" / "svm" / "metadata.json",
        MODEL_DIR / "models" / "svm" / "scaler.pkl",
    )
    _load_pickle_entry(
        "decision_tree",
        MODEL_DIR / "models" / "decision_tree" / "model.pkl",
        MODEL_DIR / "models" / "decision_tree" / "metadata.json",
        None,
    )

    onnx_path = MODEL_DIR / "models" / "onnx" / "cardio_model.onnx"
    if onnx_path.exists():
        try:
            session = onnxruntime.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )
            input_shape = session.get_inputs()[0].shape
            n_features = input_shape[1]
            if not isinstance(n_features, int) or n_features % N_MELS:
                raise RuntimeError("dimension d'entree ONNX incompatible")
            # Lecture des métriques ONNX depuis metadata.json (si existant) ou depuis SVM
            onnx_meta_path = MODEL_DIR / "models" / "onnx" / "metadata.json"
            if not onnx_meta_path.exists():
                onnx_meta_path = MODEL_DIR / "models" / "svm" / "metadata.json"
            onnx_metadata = json.loads(onnx_meta_path.read_text()) if onnx_meta_path.exists() else {}
            _models["onnx"] = {
                "kind": "onnx",
                "session": session,
                "fixed_frames": n_features // N_MELS,
                "metadata": onnx_metadata,
            }
        except Exception as exc:
            _record_load_error("onnx", f"chargement impossible: {exc}")
    else:
        _record_load_error("onnx", "artefact manquant")

    _load_torch_entry(
        "cnn",
        MODEL_DIR / "models" / "cnn" / "best_model.pt",
        MODEL_DIR / "models" / "cnn" / "metadata.json",
        CustomCNN(),
    )
    _load_torch_entry(
        "cnn_transfer",
        MODEL_DIR / "models" / "cnn_transfer" / "best_model.pt",
        MODEL_DIR / "models" / "cnn_transfer" / "metadata.json",
        _build_transfer_model(),
    )

    # --- Modèles Keras (CNN custom retrained + Transformer-CNN) ---
    _load_keras_entry(
        "transformer_cnn",
        MODEL_DIR / "models" / "transformer_cnn" / "best_model.keras",
        MODEL_DIR / "models" / "transformer_cnn" / "metadata.json",
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": sorted(_models),
        "skipped": [f"{name}: {reason}" for name, reason in sorted(_load_errors.items())],
    }


def _prepare_audio(raw_bytes: bytes) -> tuple[np.ndarray, int, float]:
    signal, sample_rate = librosa.load(io.BytesIO(raw_bytes), sr=SR)
    duration_seconds = round(len(signal) / sample_rate, 2)
    return _fix_waveform_length(signal, sample_rate), sample_rate, duration_seconds


def _features_for_entry(entry: dict, signal: np.ndarray, sample_rate: int) -> np.ndarray:
    metadata = entry.get("metadata", {})
    if metadata.get("feature_type") == "mfcc_mean_13":
        return extract_mfcc_features(signal, sample_rate, already_fixed=True)
    fixed_frames = entry.get("fixed_frames", metadata.get("fixed_frames"))
    if fixed_frames is None:
        raise RuntimeError("fixed_frames manquant dans les metadonnees")
    return extract_mel_features(signal, sample_rate, int(fixed_frames), already_fixed=True)


def _predict_sklearn(entry: dict, features: np.ndarray) -> tuple[str, float]:
    input_features = features.reshape(1, -1)
    scaler = entry["scaler"]
    if scaler is not None:
        input_features = scaler.transform(input_features)
    model = entry["model"]
    probabilities = model.predict_proba(input_features)[0]
    predicted_class = int(model.predict(input_features)[0])
    if predicted_class not in (0, 1) or len(probabilities) != len(LABELS):
        raise RuntimeError("sortie du modele sklearn invalide")
    return LABELS[predicted_class], float(probabilities[predicted_class])


def _predict_onnx(entry: dict, features: np.ndarray) -> tuple[str, float]:
    outputs = entry["session"].run(None, {"input": features.reshape(1, -1).astype(np.float32)})
    if len(outputs) < 2:
        raise RuntimeError("sortie ONNX sans probabilites")
    probabilities = np.asarray(outputs[1])
    if probabilities.ndim != 2 or probabilities.shape != (1, len(LABELS)):
        raise RuntimeError("dimensions de probabilites ONNX invalides")
    predicted_class = int(np.argmax(probabilities[0]))
    return LABELS[predicted_class], float(probabilities[0, predicted_class])


def _predict_torch(entry: dict, features: np.ndarray) -> tuple[str, float]:
    metadata = entry["metadata"]
    fixed_frames = int(metadata["fixed_frames"])
    inputs = torch.from_numpy(features.reshape(1, 1, N_MELS, fixed_frames).astype(np.float32))
    with torch.no_grad():
        probabilities = torch.softmax(entry["model"](inputs), dim=1)[0].numpy()
    threshold = float(metadata.get("threshold", 0.5))
    predicted_class = 1 if probabilities[1] >= threshold else 0
    return LABELS[predicted_class], float(probabilities[predicted_class])


def _predict_keras(entry: dict, features: np.ndarray) -> tuple[str, float]:
    """Inférence pour un modèle Keras (CNN custom ou Transformer-CNN)."""
    metadata = entry["metadata"]
    fixed_frames = int(metadata["fixed_frames"])
    input_tensor = features.reshape(1, N_MELS, fixed_frames, 1).astype(np.float32)
    probabilities = entry["model"].predict(input_tensor, verbose=0)[0]
    threshold = float(metadata.get("best_threshold", metadata.get("threshold", 0.5)))
    predicted_class = 1 if probabilities[1] >= threshold else 0
    return LABELS[predicted_class], float(probabilities[predicted_class])


def _predict_entry(name: str, entry: dict, signal: np.ndarray, sample_rate: int) -> tuple[str, float]:
    features = _features_for_entry(entry, signal, sample_rate)
    if entry["kind"] == "sklearn":
        return _predict_sklearn(entry, features)
    if entry["kind"] == "onnx":
        return _predict_onnx(entry, features)
    if entry["kind"] == "keras":
        return _predict_keras(entry, features)
    return _predict_torch(entry, features)


def _evaluation_for_entry(entry: dict) -> dict:
    meta = entry.get("metadata", {})
    # Priorité 1 : clé "metrics" directe (format cnn_transfer)
    metrics = meta.get("metrics", {})
    classification_report = metrics.get("classification_report", {})
    abnormal_metrics = classification_report.get("abnormal", {})

    # Priorité 2 : clé "mean_metrics" (format svm, decision_tree, cnn_custom, transformer_cnn)
    if not metrics:
        metrics = meta.get("mean_metrics", {})

    values = {
        "accuracy": metrics.get("accuracy_tuned", metrics.get("accuracy")),
        "balanced_accuracy": metrics.get("balanced_accuracy_tuned", metrics.get("balanced_accuracy")),
        "f1_score": metrics.get(
            "f1_score_tuned",
            metrics.get("f1_score", metrics.get("f1", abnormal_metrics.get("f1-score"))),
        ),
        "abnormal_recall": metrics.get(
            "abnormal_recall_tuned",
            metrics.get(
                "abnormal_recall",
                metrics.get("recall", abnormal_metrics.get("recall")),
            ),
        ),
        "precision": metrics.get(
            "abnormal_precision_tuned",
            metrics.get(
                "abnormal_precision",
                metrics.get("precision", abnormal_metrics.get("precision")),
            ),
        ),
        "specificity": metrics.get("specificity_tuned", metrics.get("specificity")),
    }
    clean_values = {
        key: round(float(value), 4)
        for key, value in values.items()
        if isinstance(value, (int, float))
    }
    score = next(
        (clean_values[key] for key in ("f1_score", "balanced_accuracy", "accuracy") if key in clean_values),
        None,
    )
    return {"score": score, "metrics": clean_values}


def _result(name: str, entry: dict, prediction: str, confidence: float) -> dict:
    return {
        "model": name,
        "prediction": prediction,
        "confidence": round(max(0.0, min(1.0, confidence)), 4),
        "evaluation": _evaluation_for_entry(entry),
    }


@app.post("/predict_all")
async def predict_all(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    try:
        signal, sample_rate, _duration_seconds = _prepare_audio(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible de lire l'audio: {exc}")

    models = []
    skipped = [f"{name}: {reason}" for name, reason in sorted(_load_errors.items())]
    for name in MODEL_ORDER:
        entry = _models.get(name)
        if entry is None:
            continue
        try:
            prediction, confidence = _predict_entry(name, entry, signal, sample_rate)
            models.append(_result(name, entry, prediction, confidence))
        except Exception as exc:
            skipped.append(f"{name}: prediction impossible ({exc})")

    model_position = {name: index for index, name in enumerate(MODEL_ORDER)}
    models.sort(
        key=lambda item: (
            item["evaluation"]["score"] is not None,
            item["evaluation"]["score"] if item["evaluation"]["score"] is not None else -1,
            -model_position[item["model"]],
        ),
        reverse=True,
    )
    top_models = models[:3]
    if models:
        votes = Counter(item["prediction"] for item in models)
        ensemble_vote = max(votes, key=lambda label: (votes[label], label == "abnormal"))
        champion = models[0]
    else:
        ensemble_vote = None
        champion = None

    return {
        "ensemble_vote": ensemble_vote,
        "champion": champion,
        "models": models,
        "top_models": top_models,
        "skipped": skipped,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    model_name: ModelName = Query("svm", alias="model"),
):
    entry = _models.get(model_name)
    if entry is None or entry["kind"] != "sklearn":
        raise HTTPException(status_code=404, detail=f"Modele indisponible: {model_name}")

    raw_bytes = await file.read()
    try:
        signal, sample_rate, duration_seconds = _prepare_audio(raw_bytes)
        predicted_label, confidence = _predict_entry(model_name, entry, signal, sample_rate)
        features = _features_for_entry(entry, signal, sample_rate)
        input_features = features.reshape(1, -1)
        if entry["scaler"] is not None:
            input_features = entry["scaler"].transform(input_features)
        probabilities = entry["model"].predict_proba(input_features)[0]
        probability_map = {
            label: round(float(probabilities[index]), 4)
            for index, label in enumerate(LABELS)
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible d'analyser l'audio: {exc}")

    return PredictionResponse(
        label=predicted_label,
        confidence=round(confidence, 4),
        model_used=model_name,
        probabilities=probability_map,
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
    )
