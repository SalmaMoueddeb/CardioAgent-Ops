import io
import json
import pickle
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, field_validator

from features import extract_mel_feature

MODEL_DIR = Path(__file__).resolve().parent.parent
LABELS = ("normal", "abnormal")
ModelName = Literal["svm", "decision_tree"]

app = FastAPI(title="CardioAgent-Ops - audio-engine")

_models: dict[str, tuple[object, object | None, dict]] = {}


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


@app.on_event("startup")
def load_artifacts() -> None:
    """Charge le modele, le scaler et les metadonnees une seule fois au demarrage."""
    global _models
    artifacts = {
        "svm": (
            MODEL_DIR / "models" / "svm" / "model.pkl",
            MODEL_DIR / "models" / "svm" / "scaler.pkl",
            MODEL_DIR / "models" / "svm" / "metadata.json",
        ),
        "decision_tree": (
            MODEL_DIR / "models" / "decision_tree" / "model.pkl",
            None,
            MODEL_DIR / "models" / "decision_tree" / "metadata.json",
        ),
    }
    for name, (model_path, scaler_path, metadata_path) in artifacts.items():
        if not model_path.exists() or not metadata_path.exists():
            if name == "decision_tree":
                continue
            raise RuntimeError(f"Artefacts introuvables pour le modele {name}.")
        with model_path.open("rb") as f:
            model = pickle.load(f)
        scaler = None
        if scaler_path is not None:
            with scaler_path.open("rb") as f:
                scaler = pickle.load(f)
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("fixed_frames") is None or metadata.get("classes") not in (None, list(LABELS)):
            raise RuntimeError(f"Metadonnees invalides pour le modele {name}.")
        _models[name] = (model, scaler, metadata)
    if not _models:
        raise RuntimeError("Aucun modele valide n'est disponible.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": sorted(_models),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    model_name: ModelName = Query("svm", alias="model"),
):
    if model_name not in _models:
        raise HTTPException(status_code=404, detail=f"Modele indisponible: {model_name}")
    model, scaler, metadata = _models[model_name]

    fixed_frames = metadata.get("fixed_frames")
    if fixed_frames is None:
        raise HTTPException(status_code=503, detail="metadata.json incomplet (fixed_frames manquant)")

    raw_bytes = await file.read()

    try:
        features, duration_seconds = extract_mel_feature(io.BytesIO(raw_bytes), fixed_frames)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible de lire l'audio: {exc}")

    input_features = features.reshape(1, -1)
    features_scaled = scaler.transform(input_features) if scaler is not None else input_features

    pred_class = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]

    label_map = {index: label for index, label in enumerate(LABELS)}
    if pred_class not in label_map or len(probabilities) != len(LABELS):
        raise HTTPException(status_code=500, detail="Sortie du modele invalide")
    predicted_label = label_map[pred_class]
    confidence = float(probabilities[pred_class])
    probability_map = {label: float(probabilities[index]) for index, label in enumerate(LABELS)}

    return PredictionResponse(
        label=predicted_label,
        confidence=round(confidence, 4),
        model_used=model_name,
        probabilities={label: round(value, 4) for label, value in probability_map.items()},
        duration_seconds=duration_seconds,
        sample_rate=2000,
    )