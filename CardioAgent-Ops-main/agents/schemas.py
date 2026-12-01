"""Schémas Pydantic v2 pour la validation et le typage du service multi-agents CardioAgent."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class EvaluationMetrics(BaseModel):
    accuracy: float | None = None
    balanced_accuracy: float | None = None
    f1_score: float | None = None
    abnormal_recall: float | None = None
    precision: float | None = None
    specificity: float | None = None


class ModelEvaluation(BaseModel):
    score: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class AudioModelResult(BaseModel):
    model: str
    prediction: Literal["normal", "abnormal"]
    confidence: float = Field(ge=0.0, le=1.0)
    evaluation: ModelEvaluation = Field(default_factory=ModelEvaluation)


class AudioSummary(BaseModel):
    filename: str
    true_label: str | None = None
    ensemble_vote: Literal["normal", "abnormal"]
    champion_model: str
    champion_confidence: float = Field(ge=0.0, le=1.0)
    abnormal_models_count: int
    total_models_count: int


class ClinicalHypothesis(BaseModel):
    pathology: str = Field(description="Nom de la pathologie ou état physiologique suspecté.")
    probability_level: Literal["faible", "modérée", "élevée"] = Field(
        description="Niveau de probabilité clinique estimé."
    )
    arguments: list[str] = Field(
        default_factory=list,
        description="Arguments acoustiques et physiopathologiques soutenant l'hypothèse.",
    )


class ClinicalRecommendation(BaseModel):
    urgency: Literal["urgence", "consultation_prioritaire", "suivi_standard", "aucun_traitement"] = Field(
        description="Niveau d'urgence clinique."
    )
    actions: list[str] = Field(
        default_factory=list,
        description="Examens complémentaires préconisés (ex. ETT, ECG, Holter).",
    )
    differential_diagnoses: list[str] = Field(
        default_factory=list,
        description="Diagnostics différentiels à écarter.",
    )


class AuditReport(BaseModel):
    is_valid: bool = Field(description="Indique si le rapport passe tous les contrôles de sécurité.")
    coherence_score: float = Field(
        ge=0.0, le=1.0, description="Score de cohérence entre audio-engine et raisonnement LLM."
    )
    confidence_assessment: str = Field(
        description="Commentaire sur la fiabilité statistique des prédictions."
    )
    safety_disclaimer: str = Field(
        default="Outil d'aide à la décision expérimentale. Ne constitue pas un dispositif médical de diagnostic.",
        description="Mention légale obligatoire.",
    )
    corrections_applied: list[str] = Field(
        default_factory=list,
        description="Ajustements ou réserves formulés par l'agent auditeur.",
    )


class CardioAgentReport(BaseModel):
    audio_summary: AudioSummary
    clinical_reasoning: str = Field(
        description="Synthèse textuelle rédigée par le LLM cardiologique fine-tuné."
    )
    hypotheses: list[ClinicalHypothesis] = Field(default_factory=list)
    recommendations: ClinicalRecommendation
    audit: AuditReport
    latency_seconds: float = Field(ge=0.0)


class OrchestrationResponse(BaseModel):
    """Réponse globale enrichie assurant la compatibilité avec l'interface web existante."""
    filename: str
    true_label: str | None = None
    ensemble_vote: Literal["normal", "abnormal"]
    champion: dict[str, Any] | None = None
    models: list[dict[str, Any]] = Field(default_factory=list)
    top_models: list[dict[str, Any]] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    agent_report: CardioAgentReport
