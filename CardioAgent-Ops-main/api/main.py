import io
import os
from pathlib import Path

import httpx
import librosa
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from typing import Literal
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="CardioAgent-Ops - api-gateway")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8050", "http://127.0.0.1:8050", "null"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

DATASET_DIR = Path(__file__).parent / "ourdataset" / "train"
AUDIO_ENGINE_URL = os.environ.get("AUDIO_ENGINE_URL", "http://localhost:8001")
AGENT_ORCHESTRATOR_URL = os.environ.get("AGENT_ORCHESTRATOR_URL", "http://localhost:8002")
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
async def analyze_pcg(
    file: UploadFile | None = File(None),
    label: Literal["normal", "abnormal"] | None = Form(None),
    filename: str | None = Form(None),
):
    if file is not None and file.filename:
        file_bytes = await file.read()
        submitted_filename = file.filename or "audio.wav"
        response_filename = Path(submitted_filename).name
        true_label = None
    elif label is not None and filename is not None:
        file_path = recording_path(label, filename)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"Fichier introuvable: {label}/{filename}")
        file_bytes = file_path.read_bytes()
        response_filename = file_path.name
        true_label = label
    else:
        raise HTTPException(status_code=422, detail="Fournissez un fichier audio WAV")

    content_type = file.content_type if file is not None else "audio/wav"
    upload_file_payload = (response_filename, file_bytes, content_type or "audio/wav")

    # 1. Tentative d'analyse enrichie via agent-orchestrator (LangGraph Multi-Agents)
    try:
        data_payload = {"true_label": true_label} if true_label else {}
        agent_resp = httpx.post(
            f"{AGENT_ORCHESTRATOR_URL}/analyze",
            files={"file": upload_file_payload},
            data=data_payload,
            timeout=45.0,
        )
        if agent_resp.status_code == 200:
            result = agent_resp.json()
            result["filename"] = response_filename
            result["true_label"] = true_label
            return result
    except Exception:
        # Fallback gracieux vers audio-engine direct si l'orchestrateur est indisponible
        pass

    # 2. Inférence directe de repli via audio-engine
    try:
        response = httpx.post(
            f"{AUDIO_ENGINE_URL}/predict_all",
            files={"file": upload_file_payload},
            timeout=30.0,
        )
        response.raise_for_status()
        prediction = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Services d'inférence indisponibles (orchestrateur et audio-engine {AUDIO_ENGINE_URL}) : {exc}",
        )

    return {"filename": response_filename, "true_label": true_label, **prediction}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
