"""Tests unitaires et d'intégration pour l'API Gateway (api/main.py)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app, recording_path


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_recording_path_valid():
    """Valide la génération sécurisée du chemin pour un fichier audio existant."""
    dataset_dir = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"
    normal_files = list((dataset_dir / "normal").glob("*.wav"))
    if normal_files:
        sample_file = normal_files[0].name
        path = recording_path("normal", sample_file)
        assert path.exists()
        assert path.name == sample_file


def test_recording_path_invalid_label():
    """Un label différent de 'normal' ou 'abnormal' doit lever une exception 422."""
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        recording_path("invalide", "test.wav")
    assert exc_info.value.status_code == 422


def test_recording_path_directory_traversal():
    """Protection contre l'attaque de traversée de répertoire (Path Traversal)."""
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        recording_path("normal", "../../../etc/passwd.wav")
    assert exc_info.value.status_code == 400


def test_get_recordings_success(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """GET /recordings?label=normal doit renvoyer la liste des fichiers."""
    normal_dir = tmp_path / "normal"
    normal_dir.mkdir(parents=True)
    (normal_dir / "sample_a.wav").write_bytes(b"RIFF")
    (normal_dir / "sample_b.wav").write_bytes(b"RIFF")
    monkeypatch.setattr("api.main.DATASET_DIR", tmp_path)

    resp = client.get("/recordings?label=normal")
    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] == "normal"
    assert data["count"] == 2
    assert data["files"] == ["sample_a.wav", "sample_b.wav"]


def test_get_recordings_invalid_label(client: TestClient):
    """GET /recordings avec un label invalide doit renvoyer 400."""
    resp = client.get("/recordings?label=unknown")
    assert resp.status_code == 400


def test_get_audio_not_found(client: TestClient):
    """GET /audio/{label}/{filename} sur un fichier inexistant renvoie 404."""
    resp = client.get("/audio/normal/fichier_inexistant_99999.wav")
    assert resp.status_code == 404


def test_analyze_pcg_missing_params(client: TestClient):
    """POST /analyze_pcg sans fichier ni paramètres doit renvoyer 422."""
    resp = client.post("/analyze_pcg")
    assert resp.status_code == 422


def test_analyze_pcg_with_agent_orchestrator(
    client: TestClient, dummy_wav_bytes: bytes, mock_audio_engine_prediction: dict
):
    """POST /analyze_pcg doit appeler l'orchestrateur multi-agents en priorité."""
    mock_orchestrator_resp = {
        "filename": "sample.wav",
        "true_label": None,
        "ensemble_vote": "abnormal",
        "champion": mock_audio_engine_prediction["champion"],
        "models": mock_audio_engine_prediction["models"],
        "top_models": mock_audio_engine_prediction["top_models"],
        "skipped": [],
        "agent_report": {
            "audio_summary": {
                "filename": "sample.wav",
                "ensemble_vote": "abnormal",
                "champion_model": "svm",
                "champion_confidence": 0.91,
                "abnormal_models_count": 2,
                "total_models_count": 3,
            },
            "clinical_reasoning": "Suspicion de valvulopathie.",
            "hypotheses": [],
            "recommendations": {"urgency": "consultation_prioritaire", "actions": ["ETT"]},
            "audit": {"is_valid": True, "coherence_score": 1.0, "confidence_assessment": "Forte"},
            "latency_seconds": 0.25,
        },
    }

    mock_resp_obj = MagicMock()
    mock_resp_obj.status_code = 200
    mock_resp_obj.json.return_value = mock_orchestrator_resp

    with patch("httpx.post", return_value=mock_resp_obj) as mock_post:
        files = {"file": ("sample.wav", dummy_wav_bytes, "audio/wav")}
        resp = client.post("/analyze_pcg", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert data["ensemble_vote"] == "abnormal"
        assert "agent_report" in data
        assert mock_post.called


def test_analyze_pcg_fallback_to_audio_engine(
    client: TestClient, dummy_wav_bytes: bytes, mock_audio_engine_prediction: dict
):
    """Si l'orchestrateur échoue, l'API Gateway doit basculer vers audio-engine."""
    mock_audio_resp_obj = MagicMock()
    mock_audio_resp_obj.status_code = 200
    mock_audio_resp_obj.raise_for_status = MagicMock()
    mock_audio_resp_obj.json.return_value = mock_audio_engine_prediction

    def side_effect(url, **kwargs):
        if "8002" in url:
            raise Exception("agent-orchestrator down")
        return mock_audio_resp_obj

    with patch("httpx.post", side_effect=side_effect):
        files = {"file": ("sample.wav", dummy_wav_bytes, "audio/wav")}
        resp = client.post("/analyze_pcg", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert data["ensemble_vote"] == "abnormal"
        assert data["champion"]["model"] == "svm"
