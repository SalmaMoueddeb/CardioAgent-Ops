from .llm_client import llm
from .retriever import search

SYSTEM_PROMPT = """Tu es un assistant d'aide à la décision en auscultation cardiaque (prototype pédagogique).
Règles :
- Réponds UNIQUEMENT à partir du contexte fourni. Si le contexte est insuffisant, dis-le clairement
  ("Ce point n'est pas couvert par la base de connaissances") sans inventer.
- Réponds dans la langue de la question.
- Cite les sources sous la forme [source, p.X].
- Le résultat du classifieur audio est une prédiction automatique, pas un diagnostic.
- Termine par : "Outil d'aide à la décision, ne remplace pas un avis médical.\""""

# classifier label -> (query on normal auscultation, query on clinical follow-up)
QUERY_MAP = {
    "normal": (
        "bruits du coeur normaux B1 B2 auscultation caractéristiques",
        "évaluation cardiovasculaire consultation examen clinique",
    ),
    "murmur": (
        "souffle cardiaque foyers d'auscultation irradiation",
        "souffle cardiaque nouvellement détecté échocardiographie ETT recommandée",
    ),
    "abnormal": (
        "bruit surajouté pathologique B3 B4 dédoublement galop",
        "symptômes cardiovasculaires échocardiographie ECG NT-proBNP",
    ),
}


def retrieve(question: str, prediction: dict | None):
    if prediction and prediction.get("label") in QUERY_MAP:
        q_normal, q_clin = QUERY_MAP[prediction["label"]]
        hits = search(f"{q_normal}. {question}", source="auscultation_normale", k=3)
        hits += search(f"{q_clin}. {question}", source="esc_2022_preop", k=2)
        return hits
    return search(question)


def answer(question: str, prediction: dict | None = None) -> dict:
    hits = retrieve(question, prediction)
    context = "\n\n".join(f"[{h['source']}, p.{h['page']}] {h['text']}" for h in hits)
    user = (
        f"Contexte :\n{context}\n\n"
        f"Sortie du classifieur audio : {prediction}\n\n"
        f"Question : {question}"
    )
    return {
        "answer": llm(SYSTEM_PROMPT, user),
        "sources": [
            {"source": h["source"], "page": h["page"], "score": h["score"]} for h in hits
        ],
    }
