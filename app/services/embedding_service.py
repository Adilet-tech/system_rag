import requests
import time

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)
MAX_EMBEDDING_CHARS = 1200
EMBED_RETRY_DELAY_SEC = 0.25


class EmbeddingService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def is_ready(self) -> bool:
        try:
            response = requests.get(
                f"{self.settings.ollama_base_url}/api/tags",
                timeout=min(self.settings.embed_timeout_sec, 10),
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            target = self.settings.embedding_model
            return any(
                model.get("name") == target or model.get("name", "").startswith(f"{target}:")
                for model in models
            )
        except (requests.RequestException, ValueError, AttributeError):
            return False

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        # Local-first stability is preferred over throughput here. Ollama embedding runners proved
        # unstable on large legal ingests, so Stage 2 uses normalized, truncated, serial requests.
        prepared_texts = [self._prepare_text(text) for text in texts]
        return [self._embed_single(text) for text in prepared_texts]

    def _embed_single(self, text: str) -> list[float]:
        last_error: ExternalServiceError | None = None
        for embed_call in (
            lambda: self._embed_batch([text])[0],
            lambda: self._embed_legacy(text),
        ):
            for attempt in range(2):
                try:
                    return embed_call()
                except ExternalServiceError as exc:
                    last_error = exc
                    # Retry is intentionally narrow: one short backoff and only for EOF-style
                    # runner disconnects. This avoids hiding persistent Ollama failures behind
                    # long request times or unbounded retries.
                    if "EOF" in exc.detail and attempt == 0:
                        time.sleep(EMBED_RETRY_DELAY_SEC)
                        continue
                    break

        if last_error is None:
            raise ExternalServiceError("Embedding сервисі қолжетімсіз.")
        raise last_error

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            response = requests.post(
                f"{self.settings.ollama_base_url}/api/embed",
                json={"model": self.settings.embedding_model, "input": texts},
                timeout=self.settings.embed_timeout_sec,
            )
            response.raise_for_status()
            payload = response.json()
            embeddings = payload.get("embeddings")
            if embeddings is None and "embedding" in payload:
                embeddings = [payload["embedding"]]
            if not embeddings:
                raise KeyError("embeddings")
            return embeddings
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise self._build_embedding_error(exc, endpoint="/api/embed") from exc

    def _embed_legacy(self, text: str) -> list[float]:
        try:
            response = requests.post(
                f"{self.settings.ollama_base_url}/api/embeddings",
                json={"model": self.settings.embedding_model, "prompt": text},
                timeout=self.settings.embed_timeout_sec,
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise self._build_embedding_error(exc, endpoint="/api/embeddings") from exc

    @staticmethod
    def _prepare_text(text: str) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= MAX_EMBEDDING_CHARS:
            return normalized

        head = normalized[: MAX_EMBEDDING_CHARS // 2].rstrip()
        tail = normalized[-(MAX_EMBEDDING_CHARS // 2) :].lstrip()
        return f"{head}\n...\n{tail}"

    def _build_embedding_error(
        self,
        exc: requests.RequestException | KeyError | ValueError,
        endpoint: str,
    ) -> ExternalServiceError:
        detail = (
            f"Embedding сервисі қолжетімсіз ({endpoint}). "
            "Ollama іске қосылғанын және embedding моделі жүктелгенін тексеріңіз."
        )
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            response_text = (exc.response.text or "").strip().replace("\n", " ")
            if len(response_text) > 300:
                response_text = f"{response_text[:300]}..."
            detail = f"{detail} HTTP {exc.response.status_code}: {response_text or 'empty response'}"
        elif isinstance(exc, requests.RequestException):
            detail = f"{detail} {exc.__class__.__name__}: {exc}"

        logger.warning(
            "embedding_request_failed",
            extra={
                "event": "embedding_request_failed",
                "endpoint": endpoint,
                "error_detail": detail,
            },
        )
        return ExternalServiceError(detail)
