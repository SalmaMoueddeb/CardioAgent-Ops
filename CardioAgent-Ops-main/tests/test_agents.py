"""Tests unitaires et d'intégration pour le module Multi-Agents (agents/)."""

from __future__ import annotations

import asyncio
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agents.app import app as agents_app
from agents.graph import auditor_node, reasoning_llm_agent_node
from agents.schemas import (
    AuditReport,
    AudioSummary,
    CardioAgentReport,
    ClinicalHypothesis,
    ClinicalRecommendation,
    OrchestrationResponse,
)


# ───────────────────────── Tests des Schémas Pydantic ─────────────────────────
def test_audio_summary_valid():
    """Valide l'instanciation correcte d'un résumé audio Pydantic."""
    summary = AudioSummary(
        filename="test.wav",
        true_label="normal",
        ensemble_vote="normal",
        champion_model="svm",
        champion_confidence=0.88,
        abnormal_models_count=0,
        total_models_count=5,
    )
    assert summary.ensemble_vote == "normal"
    assert summary.champion_confidence == 0.88


def test_audio_summary_invalid_confidence():
    """Une confiance hors intervalle [0, 1] doit lever une ValidationError."""
    with pytest.raises(ValidationError):
        AudioSummary(
            filename="test.wav",
            ensemble_vote="normal",
            champion_model="svm",
            champion_confidence=1.5,  # Invalide (>1.0)
            abnormal_models_count=0,
            total_models_count=5,
        )


def test_clinical_recommendation_schema():
    """Vérifie les niveaux d'urgence autorisés dans ClinicalRecommendation."""
    rec = ClinicalRecommendation(
        urgency="consultation_prioritaire",
        actions=["Échocardiographie-Doppler Transthoracique (ETT)"],
        differential_diagnoses=["Insuffisance mitrale"],
    )
    assert rec.urgency == "consultation_prioritaire"
    assert len(rec.actions) == 1


# ───────────────────────── Tests de l'Agent Auditeur (Guardrails) ─────────────
def test_auditor_guardrail_normal_reclassifies_emergency():
    """Guardrail 1 : Si le vote acoustique est normal mais que le LLM a formulé une urgence,
    l'auditeur requalifie en 'aucun_traitement' et ajuste le score de cohérence."""
    state = {
        "filename": "patient_normal.wav",
        "audio_engine_result": {
            "ensemble_vote": "normal",
            "champion": {"model": "svm", "confidence": 0.95},
            "models": [{"prediction": "normal"}, {"prediction": "normal"}],
        },
        "clinical_reasoning": "Raisonnement erroné évoquant une chirurgie d'urgence.",
        "hypotheses": [{"pathology": "Urgence chirurgicale", "probability_level": "élevée", "arguments": []}],
        "recommendations": {"urgency": "urgence", "actions": []},
    }

    result = asyncio.run(auditor_node(state))
    resp = result["final_response"]
    agent_report = resp["agent_report"]

    assert agent_report["recommendations"]["urgency"] == "aucun_traitement"
    assert agent_report["audit"]["coherence_score"] < 1.0
    assert any("Requalification" in c for c in agent_report["audit"]["corrections_applied"])


def test_auditor_guardrail_abnormal_forces_consultation_and_ett():
    """Guardrail 2 : Si le vote acoustique est anormal mais que le LLM conclut à aucun traitement,
    l'auditeur impose une consultation prioritaire et l'ajout d'une ETT."""
    state = {
        "filename": "patient_souffle.wav",
        "audio_engine_result": {
            "ensemble_vote": "abnormal",
            "champion": {"model": "svm", "confidence": 0.89},
            "models": [{"prediction": "abnormal"}, {"prediction": "abnormal"}],
        },
        "clinical_reasoning": "Minimise l'anomalie acoustique.",
        "hypotheses": [{"pathology": "Souffle bénin", "probability_level": "faible", "arguments": []}],
        "recommendations": {"urgency": "aucun_traitement", "actions": []},
    }

    result = asyncio.run(auditor_node(state))
    resp = result["final_response"]
    agent_report = resp["agent_report"]

    assert agent_report["recommendations"]["urgency"] == "consultation_prioritaire"
    assert "Échocardiographie-Doppler Transthoracique (ETT)" in agent_report["recommendations"]["actions"]
    assert agent_report["audit"]["coherence_score"] < 1.0


def test_auditor_coherent_analysis():
    """Une analyse cohérente doit obtenir un score de cohérence de 1.0 sans corrections."""
    state = {
        "filename": "patient_souffle.wav",
        "audio_engine_result": {
            "ensemble_vote": "abnormal",
            "champion": {"model": "svm", "confidence": 0.92},
            "models": [{"prediction": "abnormal"}, {"prediction": "abnormal"}],
        },
        "clinical_reasoning": "Suspicion de rétrécissement aortique calcifié.",
        "hypotheses": [{"pathology": "Sténose aortique", "probability_level": "élevée", "arguments": ["Souffle 3/6"]}],
        "recommendations": {
            "urgency": "consultation_prioritaire",
            "actions": ["Échocardiographie-Doppler Transthoracique (ETT)", "ECG"],
            "differential_diagnoses": ["Insuffisance mitrale"],
        },
    }

    result = asyncio.run(auditor_node(state))
    resp = result["final_response"]
    agent_report = resp["agent_report"]

    assert agent_report["audit"]["coherence_score"] == 1.0
    assert agent_report["audit"]["is_valid"] is True
    assert len(agent_report["audit"]["corrections_applied"]) == 0


# ───────────────────────── Tests du Nœud de Raisonnement (Fallback) ───────────
def test_reasoning_node_deterministic_fallback():
    """En cas d'indisponibilité du serveur LLM, le nœud bascule sur une synthèse experte déterministe."""
    state = {
        "audio_engine_result": {
            "ensemble_vote": "abnormal",
            "champion": {"model": "svm", "confidence": 0.88},
            "models": [{"prediction": "abnormal"}],
        }
    }

    result = asyncio.run(reasoning_llm_agent_node(state))
    assert "clinical_reasoning" in result
    assert "hypotheses" in result
    assert "recommendations" in result
    assert result["recommendations"]["urgency"] in ("consultation_prioritaire", "suivi_standard")


# ───────────────────────── Tests FastAPI Orchestrateur ────────────────────────
def test_agents_health_endpoint():
    """GET /health de l'orchestrateur renvoie 200 avec le statut des dépendances."""
    client = TestClient(agents_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["port"] == 8002
    assert "rag_status" in data
