from pathlib import Path
import sys
from urllib.parse import urlparse

import requests
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm_client import (
    _is_cloud_ollama,
    _is_local_ollama,
    _openai_base_url,
    llm,
)
from app.config import (
    LLM_API_KEY,
    LLM_MODEL,
    QDRANT_API_KEY,
    QDRANT_URL,
)


def _llm_models_url() -> tuple[str, str, bool]:
    parsed = urlparse(_openai_base_url())
    if _is_local_ollama():
        return f"{parsed.scheme}://{parsed.netloc}/api/tags", "Local Ollama", True
    if _is_cloud_ollama():
        return "https://ollama.com/api/tags", "Ollama Cloud", False
    return f"{_openai_base_url()}/models", "OpenAI-compatible provider", False


def check_qdrant() -> bool:
    try:
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=10)
        collections = client.get_collections().collections
        names = ", ".join(collection.name for collection in collections) or "(none)"
        print(f"Qdrant: OK (collections: {names})")
        return True
    except Exception as exc:
        print(f"Qdrant: FAIL ({exc})")
        return False


def check_llm() -> bool:
    models_url, provider, is_local = _llm_models_url()
    headers = (
        {"Authorization": f"Bearer {LLM_API_KEY}"}
        if LLM_API_KEY and not is_local
        else {}
    )
    try:
        response = requests.get(
            models_url,
            headers=headers,
            timeout=(10, 30),
        )
        response.raise_for_status()
        model_data = response.json()
        model_list = model_data.get("models", model_data.get("data", []))
        names = [
            model.get("name") or model.get("model") or model.get("id")
            for model in model_list
            if isinstance(model, dict)
        ]
        names = [name for name in names if name]
        endpoint = "Local Ollama" if is_local else provider
        print(f"{endpoint} models: {', '.join(names) or '(none listed)'}")
        if LLM_MODEL and names and LLM_MODEL not in names:
            print(f"Configured model '{LLM_MODEL}' was not listed by {models_url}; testing it directly.")
    except (requests.RequestException, ValueError, AttributeError) as exc:
        print(f"Model list: FAIL ({exc})")

    try:
        reply = llm("Reply with OK only.", "OK?")
        print(f"LLM: OK (model '{LLM_MODEL}' works; response: {reply.strip()!r})")
        return True
    except RuntimeError as exc:
        print(f"LLM: FAIL ({exc})")
        return False


def main() -> None:
    qdrant_ok = check_qdrant()
    llm_ok = check_llm()
    if not qdrant_ok or not llm_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
