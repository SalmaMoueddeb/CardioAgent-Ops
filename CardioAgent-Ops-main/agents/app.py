"""Micro-service agent-orchestrator (FastAPI, Port 8002).

Exécute le pipeline d'agents LangGraph (AudioAgent → ReasoningLLM-Agent → Auditeur).
"""

from __future__ import annotations

import time
import os
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:
    from graph import AUDIO_ENGINE_URL, LLM_SERVER_URL, orchestrator_graph
    from schemas import OrchestrationResponse
except ImportError:
    from agents.graph import AUDIO_ENGINE_URL, LLM_SERVER_URL, orchestrator_graph
    from agents.schemas import OrchestrationResponse

app = FastAPI(
    title="CardioAgent-Ops - agent-orchestrator",
    description="Service d'orchestration Multi-Agents LangGraph pour l'analyse clinique cardiologique",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Vérifie la disponibilité de l'orchestrateur et de ses dépendances."""
    dependencies = {
        "audio_engine": "unknown",
        "llm_server": "unknown",
    }

    # Test audio-engine
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{AUDIO_ENGINE_URL}/health")
            dependencies["audio_engine"] = "ok" if resp.status_code == 200 else f"status {resp.status_code}"
    except Exception as exc:
        dependencies["audio_engine"] = f"unreachable ({exc})"

    # Test llm-server
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{LLM_SERVER_URL}/api/tags")
            dependencies["llm_server"] = "ok" if resp.status_code == 200 else f"status {resp.status_code}"
    except Exception as exc:
        dependencies["llm_server"] = f"unreachable ({exc})"

    return {
        "status": "ok",
        "service": "agent-orchestrator",
        "port": 8002,
        "rag_status": "disabled (by design: fine-tuned LLM direct inference)",
        "dependencies": dependencies,
    }


@app.post("/analyze", response_model=OrchestrationResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    true_label: Literal["normal", "abnormal"] | None = Form(None),
):
    """Point d'entrée principal : lance le graphe complet AudioAgent -> Reasoning -> Auditeur."""
    filename = file.filename or "recording.wav"
    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de lecture du fichier audio : {exc}")

    if not file_bytes:
        raise HTTPException(status_code=422, detail="Le fichier audio envoyé est vide.")

    initial_state = {
        "filename": filename,
        "file_bytes": file_bytes,
        "true_label": true_label,
        "start_time": time.time(),
    }

    try:
        result_state = await orchestrator_graph.ainvoke(initial_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Échec de l'exécution du graphe multi-agents : {exc}")

    if result_state.get("error"):
        raise HTTPException(status_code=502, detail=result_state["error"])

    final_resp = result_state.get("final_response")
    if not final_resp:
        raise HTTPException(status_code=500, detail="Aucune réponse finale générée par le graphe.")

    return JSONResponse(content=final_resp)


@app.post("/orchestrate")
async def orchestrate_alias(
    file: UploadFile = File(...),
    true_label: Literal["normal", "abnormal"] | None = Form(None),
):
    """Alias pour l'endpoint /analyze."""
    return await analyze_audio(file=file, true_label=true_label)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=True)
