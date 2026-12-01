import os
from pathlib import Path

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION", "cardio_kb")
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
VECTOR_SIZE = 384  # dimension of paraphrase-multilingual-MiniLM-L12-v2
TOP_K = 4

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge"

# (source tag, file name) -- the tag is stored in the Qdrant payload and used for filtering
SOURCES = [
    ("auscultation_normale", "Auscultation-cardiaque-normale-4-4.pdf"),
    ("esc_2022_preop", "S127979602300089X.pdf"),
    ("esc_2022_preop", "esc_figure1.md"),  # optional: retyped flowchart, skipped if missing
]

# OpenAI-compatible chat endpoint (adapt to the LLM already used in your project)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
