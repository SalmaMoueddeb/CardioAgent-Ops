import io
import json
import pickle
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from features import extract_mel_feature

MODEL_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="CardioAgent-Ops - audio-engine")

_model = None
_scaler = None
_metadata = {
    "model_name": "svm",
    "kernel": "unknown",
    "feature_type": "mel_spectrogram_flatten",
    "fixed_frames": None,
}


@app.on_event("startup")
def load_artifacts() -> None:
    """Charge le modele, le scaler et les metadonnees une seule fois au demarrage."""
    global _model, _scaler, _metadata

    model_path = MODEL_DIR / "svm_model.pkl"
    scaler_path = MODEL_DIR / "scaler.pkl"
    metadata_path = MODEL_DIR / "metadata.json"

    if not model_path.exists() or not scaler_path.exists() or not metadata_path.exists():
        raise RuntimeError(
            f"Artefacts introuvables dans {MODEL_DIR}. "
            "Lance d'abord svm_classification.py pour entrainer et sauvegarder le modele."
        )

    with open(model_path, "rb") as f:
        _model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        _scaler = pickle.load(f)
    with open(metadata_path) as f:
        _metadata = json.load(f)

    print(f"[audio-engine] Modele charge : {_metadata}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": _metadata.get("model_name"),
        "kernel": _metadata.get("kernel"),
        "feature_type": _metadata.get("feature_type"),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if _model is None or _scaler is None:
        raise HTTPException(status_code=503, detail="Modele non charge")

    fixed_frames = _metadata.get("fixed_frames")
    if fixed_frames is None:
        raise HTTPException(status_code=503, detail="metadata.json incomplet (fixed_frames manquant)")

    raw_bytes = await file.read()

    try:
        features, duration_seconds = extract_mel_feature(io.BytesIO(raw_bytes), fixed_frames)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible de lire l'audio: {exc}")

    features_scaled = _scaler.transform(features.reshape(1, -1))

    pred_class = int(_model.predict(features_scaled)[0])
    probabilities = _model.predict_proba(features_scaled)[0]

    label_map = {0: "normal", 1: "abnormal"}
    predicted_label = label_map[pred_class]
    confidence = float(probabilities[pred_class])

    return {
        "label": predicted_label,
        "confidence": round(confidence, 4),
        "model_used": f"{_metadata.get('model_name', 'svm')}_{_metadata.get('kernel', '')}",
        "probabilities": {
            "normal": round(float(probabilities[0]), 4),
            "abnormal": round(float(probabilities[1]), 4),
        },
        "duration_seconds": duration_seconds,
        "sample_rate": 2000,
    }