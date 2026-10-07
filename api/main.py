from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import random
import io
import librosa
import soundfile as sf
from fastapi.responses import StreamingResponse

app = FastAPI(title="CardioAgent-Ops - api-gateway")

DATASET_DIR = Path(__file__).parent / "ourdataset" / "train"


@app.get("/recordings")
def get_recordings(label: str):
    """Renvoie la liste des fichiers .wav pour 'normal' ou 'abnormal'"""
    if label not in ["normal", "abnormal"]:
        return JSONResponse({"error": "label doit etre normal ou abnormal"}, status_code=400)
    folder = DATASET_DIR / label
    if not folder.exists():
        return JSONResponse({"error": f"Dossier introuvable: {folder}"}, status_code=404)
    files = sorted(f.name for f in folder.glob("*.wav"))
    return {"label": label, "count": len(files), "files": files}


@app.get("/audio/{label}/{filename}")
def get_audio(label: str, filename: str):
    """Sert le fichier .wav, reconverti en 44100 Hz pour compatibilite navigateur"""
    safe_name = Path(filename).name
    file_path = DATASET_DIR / label / safe_name
    if not file_path.exists():
        return JSONResponse({"error": "Fichier introuvable"}, status_code=404)

    audio_data, original_sr = librosa.load(file_path, sr=44100)

    buffer = io.BytesIO()
    sf.write(buffer, audio_data, 44100, format="WAV")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="audio/wav")


@app.post("/analyze_pcg")
def analyze_pcg(label: str = Form(...), filename: str = Form(...)):
    """Analyse un enregistrement (resultat simule en attendant audio-engine)"""
    safe_name = Path(filename).name
    file_path = DATASET_DIR / label / safe_name
    if not file_path.exists():
        return JSONResponse({"error": f"Fichier introuvable: {label}/{safe_name}"}, status_code=404)

    predicted_label = "abnormal" if random.random() < 0.3 else "normal"
    confidence = round(random.uniform(0.7, 0.99), 2)

    return {
        "filename": safe_name,
        "true_label": label,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "note": "Resultat simule - audio-engine pas encore connecte"
    }


# Sert le contenu de static/ a l'URL racine "/"
app.mount("/", StaticFiles(directory="static", html=True), name="static")
