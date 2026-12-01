"""Fixtures et configuration globale pour la suite de tests CardioAgent-Ops."""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

# Ajout de la racine du projet au sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_rate() -> int:
    return 2000


@pytest.fixture
def dummy_audio_signal(sample_rate: int) -> np.ndarray:
    """Signal sinusoïdal de test simulant un battement cardiaque (2.0s, 2000Hz)."""
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 50 * t) * (np.sin(2 * np.pi * 1 * t) > 0)
    return signal.astype(np.float32)


@pytest.fixture
def dummy_wav_bytes(dummy_audio_signal: np.ndarray, sample_rate: int) -> bytes:
    """Octets d'un fichier WAV valide 16-bit PCM."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        int_data = (dummy_audio_signal * 32767).astype(np.int16)
        wf.writeframes(int_data.tobytes())
    return buffer.getvalue()


@pytest.fixture
def mock_audio_engine_prediction() -> dict:
    """Réponse type du micro-service audio-engine."""
    return {
        "ensemble_vote": "abnormal",
        "champion": {
            "model": "svm",
            "prediction": "abnormal",
            "confidence": 0.9125,
            "evaluation": {"score": 0.85, "metrics": {"accuracy": 0.82, "abnormal_recall": 0.88}},
        },
        "models": [
            {
                "model": "svm",
                "prediction": "abnormal",
                "confidence": 0.9125,
                "evaluation": {"score": 0.85, "metrics": {"accuracy": 0.82}},
            },
            {
                "model": "cnn",
                "prediction": "abnormal",
                "confidence": 0.8450,
                "evaluation": {"score": 0.79, "metrics": {"accuracy": 0.78}},
            },
            {
                "model": "decision_tree",
                "prediction": "normal",
                "confidence": 0.5400,
                "evaluation": {"score": 0.65, "metrics": {"accuracy": 0.72}},
            },
        ],
        "top_models": [
            {"model": "svm", "prediction": "abnormal", "confidence": 0.9125},
            {"model": "cnn", "prediction": "abnormal", "confidence": 0.8450},
        ],
        "skipped": [],
    }
