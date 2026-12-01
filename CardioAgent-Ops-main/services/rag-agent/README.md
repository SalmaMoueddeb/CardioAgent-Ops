# RAG Agent

Local FastAPI RAG service for the French cardio-acoustic knowledge base. It
indexes the PDFs in `data/knowledge/` into Qdrant Cloud and uses Ollama for
answers grounded in retrieved passages. Ollama can run locally or in the cloud.

Run all commands below from `services/rag-agent/`.

## 1. Create a Python 3.11 virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Expected output: pip installs FastAPI, Qdrant, embedding, PDF, HTTP, and dotenv
dependencies without errors.

## 2. Configure credentials and models

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Edit `.env` and set your Qdrant Cloud URL (including `:6333`) and Qdrant API
key. Keep the `.env` file private. Embeddings use the local
`sentence-transformers` model; `LLM_MODEL` selects the separate chat model.

```dotenv
EMBED_MODEL=paraphrase-multilingual-MiniLM-L12-v2
VECTOR_SIZE=384
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=replace_with_groq_api_key
LLM_MODEL=openai/gpt-oss-120b
```

`EMBED_MODEL` is downloaded and run locally by `sentence-transformers`, so it
does not use Ollama API calls. `LLM_MODEL` must be a chat-capable model; do not
put an embedding-only model such as `qwen3-embedding:0.6b` there.

### Use Groq

Set `LLM_BASE_URL` to the OpenAI-compatible API base URL, ending in `/v1`.
Do not append `/chat/completions`; the service adds that path. Set
`LLM_API_KEY` to a Groq API key and `LLM_MODEL` to a model available to your
Groq account. The connection check queries the provider's `/models` endpoint.

### Use local Ollama on Windows

Install Ollama for Windows from [ollama.com/download/windows](https://ollama.com/download/windows),
then close and reopen PowerShell so the `ollama` command is available. From
PowerShell, download and verify the chat model:

```powershell
ollama --version
ollama pull qwen3:8b
ollama list
```

Keep `ollama` running locally. Set the three `LLM_*` values in `.env` as shown
above. Local Ollama does not require an API key; the service will use its local
OpenAI-compatible endpoint and local native endpoint as fallback, without
calling Ollama Cloud.

For Ollama Cloud instead, set `LLM_BASE_URL=https://ollama.com/v1`, provide a
valid `LLM_API_KEY`, and choose an available chat model. Cloud usage may require
credits or a subscription. If you change `EMBED_MODEL`, recreate and re-ingest
the Qdrant collection so all stored vectors use the same model and dimension.

## 3. Check connections

```bash
python scripts/check_connections.py
```

Expected output includes `Qdrant: OK (collections: ...)`, the model list from
your configured provider, and
`LLM: OK (model '<model-name>' works; response: ...)`. On failure, it prints
`Qdrant: FAIL (...)` or `LLM: FAIL (...)` and exits with a non-zero status.

## 4. Create the Qdrant collection

```bash
python -m app.create_collection
```

Expected output: `Collection 'cardio_kb' is ready.` The collection uses cosine
distance, `VECTOR_SIZE`, and keyword/integer payload indexes for `source` and
`page`.

To delete and recreate the collection (this permanently removes its indexed
data):

```bash
python -m app.create_collection --recreate
```

Expected output: `Collection 'cardio_kb' is ready.`

## 5. Ingest the PDFs

```bash
python -m app.ingest
```

Expected output: `Indexed <number> chunks into 'cardio_kb'`, where the number
depends on the PDF contents.

## 6. Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8003
```

Expected output: Uvicorn reports that the application is running at
`http://0.0.0.0:8003`. Leave this terminal running; use another terminal for
the request below.

## 7. Test `POST /ask`

Windows PowerShell:

```bash
curl.exe -X POST http://localhost:8003/ask -H "Content-Type: application/json" -d '{"question":"Que signifie un souffle cardiaque nouvellement détecté ?","prediction":{"label":"murmur","confidence":0.87}}'
```

macOS/Linux:

```bash
curl -X POST http://localhost:8003/ask -H "Content-Type: application/json" -d '{"question":"Que signifie un souffle cardiaque nouvellement détecté ?","prediction":{"label":"murmur","confidence":0.87}}'
```

Expected output: JSON with an answer grounded in retrieved context, citations
in the form `[source, p.X]`, and the medical disclaimer. A classifier prediction
is an automated result, not a diagnosis.

## 8. Evaluate retrieval

Stop the API with Ctrl+C, then run:

```bash
python -m app.evaluate
```

Expected output: per-question hit ranks followed by
`Hit@4: <hits>/12 = <percentage>`.
