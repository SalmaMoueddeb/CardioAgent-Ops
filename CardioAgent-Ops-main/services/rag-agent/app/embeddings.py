from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL

_model = SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    return _model.encode(texts, normalize_embeddings=True).tolist()
