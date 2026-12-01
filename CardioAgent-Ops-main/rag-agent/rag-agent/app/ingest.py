"""One-shot indexing job:  python -m app.ingest"""
import re
import uuid

import fitz  # pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import COLLECTION, DATA_DIR, QDRANT_URL, SOURCES, VECTOR_SIZE
from .embeddings import embed

client = QdrantClient(url=QDRANT_URL)

SKIP_PAGES = {"S127979602300089X.pdf": {1}}  # HAL cover page


def make_chunks(text: str, size: int = 700, overlap: int = 100):
    """Split on blank lines / section headings, then pack into ~size-char chunks."""
    paras = [
        p.strip()
        for p in re.split(r"\n\s*\n|\n(?=[IVX]+/|[A-D]/)", text)
        if p.strip()
    ]
    buf = ""
    for p in paras:
        if len(buf) + len(p) > size and buf:
            yield buf.strip()
            buf = buf[-overlap:] + " " + p
        else:
            buf += " " + p
    if buf.strip():
        yield buf.strip()


def read_pages(path):
    """Yield (page_number, text) for a PDF or a Markdown file."""
    if path.suffix.lower() == ".pdf":
        for pno, page in enumerate(fitz.open(path), start=1):
            if pno in SKIP_PAGES.get(path.name, set()):
                continue
            yield pno, page.get_text()
    else:
        yield 1, path.read_text(encoding="utf-8")


def run():
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    records = []  # (id, text, payload)
    for tag, fname in SOURCES:
        path = DATA_DIR / fname
        if not path.exists():
            print(f"[skip] {fname} not found")
            continue
        for pno, text in read_pages(path):
            for i, chunk in enumerate(make_chunks(text)):
                pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{fname}-{pno}-{i}"))  # idempotent
                records.append(
                    (pid, chunk, {"source": tag, "file": fname, "page": pno, "text": chunk})
                )

    for start in range(0, len(records), 64):
        batch = records[start : start + 64]
        vecs = embed([r[1] for r in batch])
        client.upsert(
            COLLECTION,
            points=[PointStruct(id=r[0], vector=v, payload=r[2]) for r, v in zip(batch, vecs)],
        )
    print(f"Indexed {len(records)} chunks into '{COLLECTION}'")


if __name__ == "__main__":
    run()
