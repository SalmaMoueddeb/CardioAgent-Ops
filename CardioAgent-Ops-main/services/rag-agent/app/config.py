import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
COLLECTION = os.getenv("COLLECTION", "cardio_kb")
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "384"))
TOP_K = 4

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge"

# (source tag, file name) -- the tag is stored in the Qdrant payload and used for filtering
SOURCES = [
    ("auscultation_normale", "Auscultation-cardiaque-normale-4-4.pdf"),
    ("esc_2022_preop", "S127979602300089X.pdf"),
]

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://ollama.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
