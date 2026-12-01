from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from .config import COLLECTION, QDRANT_URL, TOP_K
from .embeddings import embed

client = QdrantClient(url=QDRANT_URL)


def search(query: str, source: str | None = None, k: int = TOP_K) -> list[dict]:
    flt = (
        Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
        if source
        else None
    )
    res = client.query_points(
        COLLECTION, query=embed([query])[0], query_filter=flt, limit=k, with_payload=True
    )
    return [
        {
            "text": h.payload["text"],
            "source": h.payload["source"],
            "page": h.payload["page"],
            "score": round(h.score, 4),
        }
        for h in res.points
    ]
