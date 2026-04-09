# Kazakh Legal RAG API

Backend-first legal RAG service for grounded question answering over Kazakh-language нормативтік documents.
The project combines FastAPI, Ollama, Qdrant, and a local SQLite registry to ingest legal texts, preserve document lifecycle, and return answers grounded in retrieved evidence.

## Features

- `POST /ingest` for backward-compatible file ingest
- `POST /documents/ingest` for document-aware ingest with metadata
- `GET /documents` and `GET /documents/{document_id}` for registry-backed document management
- `DELETE /documents/{document_id}` and `POST /documents/{document_id}/reindex` for lifecycle operations
- `POST /ask` for grounded answers in Kazakh
- `GET /ui` for a lightweight demo interface
- `GET /health` and `GET /health/ready` for liveness/readiness checks
- Structure-aware parsing for legal sections, articles, clauses, and subclauses
- Two-level retrieval model with leaf and parent collections
- Rule-based routing for factual, structural, compare, and multi-hop questions

## Architecture

- FastAPI provides the HTTP API, validation, exception handling, and demo UI routes.
- SQLite registry is the source of truth for document state, active version, and version history.
- Qdrant stores retrieval data in two collections:
  - `QDRANT_LEAF_COLLECTION` for clause/subclause semantic retrieval
  - `QDRANT_PARENT_COLLECTION` for full-article payload and parent-context assembly
- Ollama is used for both answer generation and embeddings.
- Retrieval flow:
  - ingest uploaded file
  - parse legal structure
  - chunk and index leaf/parent records
  - retrieve evidence for `/ask`
  - assemble grounded context
  - generate and normalize the final Kazakh answer

## How To Run

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Copy environment settings:

```bash
cp .env.example .env
```

4. Start Ollama:

```bash
ollama serve
```

5. Start Qdrant:

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v "$HOME/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

6. Pull required models:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text
```

7. Run the API:

```bash
python -m uvicorn app.main:app --reload
```

Swagger UI will be available at `http://127.0.0.1:8000/docs`.
Demo UI will be available at `http://127.0.0.1:8000/ui`.

## API Example

Request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Қазақстан Республикасының мемлекеттік тілі қандай?"
  }'
```

Typical response:

```json
{
  "answer": "Қазақстан Республикасының мемлекеттік тілі - қазақ тілі. (Дереккөз: constitution_kz.md)",
  "sources": ["constitution_kz.md"],
  "request_id": "6a5f2d4e-..."
}
```

## Testing

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

## Key Configuration

- `ALLOW_NON_KAZAKH_INPUT=true` allows non-Kazakh input while still forcing Kazakh output
- `DEBUG_RETRIEVAL=false` hides retrieval debug in public `/ask` responses
- `MIN_SEARCH_SCORE=0.35` filters weak retrieval matches
- `TOP_K` and `MAX_CONTEXT_CHUNKS` control retrieval breadth and context size
- `QDRANT_LEAF_COLLECTION` stores clause/subclause vectors
- `QDRANT_PARENT_COLLECTION` stores full-article payloads for parent context assembly
- `REGISTRY_DB_PATH` sets the path to the local SQLite document registry

## Limitations

- No hybrid search or reranker yet
- No auth, rate limiting, or access control
- No background jobs or async ingestion queue
- No migration path for legacy Stage 2 points into the registry
- Local infrastructure dependencies are required: Ollama and Qdrant must be running

## Future Work

- Add hybrid retrieval and reranking
- Add background ingestion jobs and queueing
- Add auth and production hardening
- Extend UI beyond the current demo interface
- Add evaluation benchmarks and automated quality checks for legal answers
