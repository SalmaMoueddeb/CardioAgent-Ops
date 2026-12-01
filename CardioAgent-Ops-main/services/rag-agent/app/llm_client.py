from urllib.parse import urlparse

import requests

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


def _openai_base_url() -> str:
    base_url = LLM_BASE_URL.rstrip("/")
    suffix = "/chat/completions"
    if base_url.endswith(suffix):
        return base_url[: -len(suffix)]
    return base_url


def _is_local_ollama() -> bool:
    parsed = urlparse(_openai_base_url())
    return parsed.hostname in {"localhost", "127.0.0.1", "::1"}


def _is_cloud_ollama() -> bool:
    return urlparse(_openai_base_url()).hostname == "ollama.com"


def llm(system: str, user: str) -> str:
    if not LLM_MODEL:
        raise RuntimeError("LLM_MODEL is not set; configure a chat model.")
    if "embed" in LLM_MODEL.casefold():
        raise RuntimeError(
            "LLM_MODEL must be a chat model, not an embedding model. "
            "Configure the local Sentence Transformers model with EMBED_MODEL instead."
        )
    local_ollama = _is_local_ollama()
    cloud_ollama = _is_cloud_ollama()
    if not local_ollama and not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not set.")

    headers = (
        {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY and not local_ollama else {}
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    errors = []

    try:
        response = requests.post(
            f"{_openai_base_url()}/chat/completions",
            headers=headers,
            json={"model": LLM_MODEL, "temperature": 0.1, "messages": messages},
            timeout=(10, 60),
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The OpenAI-compatible endpoint returned an empty response.")
        return content.strip()
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(_format_llm_error("OpenAI-compatible endpoint", exc))

    if local_ollama or cloud_ollama:
        parsed = urlparse(_openai_base_url())
        if local_ollama:
            native_url = f"{parsed.scheme}://{parsed.netloc}/api/chat"
            native_endpoint = "local Ollama endpoint"
        else:
            native_url = "https://ollama.com/api/chat"
            native_endpoint = "native Ollama Cloud endpoint"
    else:
        raise RuntimeError("LLM request failed. " + " ".join(errors))

    try:
        response = requests.post(
            native_url,
            headers=headers,
            json={
                "model": LLM_MODEL,
                "stream": False,
                "messages": messages,
                "options": {"temperature": 0.1},
            },
            timeout=(10, 60),
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The native Ollama endpoint returned an empty response.")
        return content.strip()
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(_format_llm_error(native_endpoint, exc))

    raise RuntimeError("LLM request failed. " + " ".join(errors))


def _format_llm_error(endpoint: str, error: Exception) -> str:
    response = getattr(error, "response", None)
    if response is None:
        return f"{endpoint}: {error}."

    status = response.status_code
    detail = response.text[:300].strip()
    if status == 401:
        return f"{endpoint}: HTTP 401 (check LLM_API_KEY). {detail}"
    if status == 429:
        return f"{endpoint}: HTTP 429 (rate limit or quota exceeded). {detail}"
    return f"{endpoint}: HTTP {status}. {detail}"
