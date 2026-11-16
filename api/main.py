import io
import os
from pathlib import Path

import httpx
import librosa
import soundfile as sf
from fastapi import FastAPI, Form, HTTPException
from typing import Literal
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="CardioAgent-Ops - api-gateway")

DATASET_DIR = Path(__file__).parent / "ourdataset" / "train"
AUDIO_ENGINE_URL = os.environ.get("AUDIO_ENGINE_URL", "http://localhost:8001")
LABELS = ("normal", "abnormal")


def recording_path(label: str, filename: str) -> Path:
    if label not in LABELS:
        raise HTTPException(status_code=422, detail="label doit etre normal ou abnormal")
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() != ".wav":
        raise HTTPException(status_code=400, detail="nom de fichier audio invalide")
    path = (DATASET_DIR / label / safe_name).resolve()
    if path.parent != (DATASET_DIR / label).resolve():
        raise HTTPException(status_code=400, detail="chemin de fichier invalide")
    return path


@app.get("/recordings")
def get_recordings(label: str):
    if label not in LABELS:
        return JSONResponse({"error": "label doit etre normal ou abnormal"}, status_code=400)
    folder = DATASET_DIR / label
    if not folder.exists():
        return JSONResponse({"error": f"Dossier introuvable: {folder}"}, status_code=404)
    files = sorted(f.name for f in folder.glob("*.wav"))
    return {"label": label, "count": len(files), "files": files}


@app.get("/audio/{label}/{filename}")
def get_audio(label: Literal["normal", "abnormal"], filename: str):
    file_path = recording_path(label, filename)
    if not file_path.exists():
        return JSONResponse({"error": "Fichier introuvable"}, status_code=404)
    audio_data, _ = librosa.load(file_path, sr=44100)
    buffer = io.BytesIO()
    sf.write(buffer, audio_data, 44100, format="WAV")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="audio/wav")


@app.post("/analyze_pcg")
def analyze_pcg(
    label: Literal["normal", "abnormal"] = Form(...),
    filename: str = Form(...),
    model: Literal["svm", "decision_tree"] = Form("svm"),
):
    file_path = recording_path(label, filename)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Fichier introuvable: {label}/{filename}")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    try:
        response = httpx.post(
            f"{AUDIO_ENGINE_URL}/predict",
            files={"file": (file_path.name, file_bytes, "audio/wav")},
            params={"model": model},
            timeout=30.0,
        )
        response.raise_for_status()
        prediction = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"audio-engine indisponible ({AUDIO_ENGINE_URL}): {exc}")

    return {"filename": file_path.name, "true_label": label, **prediction}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
