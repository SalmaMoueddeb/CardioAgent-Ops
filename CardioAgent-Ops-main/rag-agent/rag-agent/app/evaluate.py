"""Retrieval hit-rate:  python -m app.evaluate
A question is a hit if one of the top-k chunks contains the expected keyword."""
import json
import re
import unicodedata

from .retriever import search

TESTS = [
    ("Où se situe le foyer mitral ?", "choc de pointe"),
    ("Quelle est la durée du premier bruit B1 ?", "0.10 seconde"),
    ("Quelle partie du stéthoscope pour les sons aigus ?", "sons aigus"),
    ("Qu'est-ce que le B3 chez le sujet jeune ?", "proto-diastolique"),
    ("Quelle position amplifie la sémiologie mitrale ?", "decubitus lateral gauche"),
    ("Le dédoublement de B2 est-il physiologique ?", "dedouble surtout au foyer pulmonaire"),
    ("Quand une ETT est-elle recommandée devant un souffle nouveau ?", "souffle cardiaque nouvellement"),
    ("Quels seuils de NT-proBNP justifient une ETT ?", "125 pg"),
    ("Qu'est-ce que le PMI ?", "perioperative myocardial"),
    ("Combien de temps avant la chirurgie arrêter les SGLT2 ?", "3 jours avant"),
    ("Délai d'arrêt du ticagrelor avant chirurgie ?", "5 jours pour le ticagrelor"),
    ("Délai de report après angioplastie programmée ?", "angioplastie coronaire programmee"),
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s)


def run(k: int = 4):
    hits, rows = 0, []
    for q, kw in TESTS:
        res = search(q, k=k)
        rank = next((i + 1 for i, r in enumerate(res) if norm(kw) in norm(r["text"])), None)
        hits += rank is not None
        rows.append({"question": q, "hit_rank": rank, "top1_score": res[0]["score"] if res else None})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"\nHit@{k}: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}")


if __name__ == "__main__":
    run()
