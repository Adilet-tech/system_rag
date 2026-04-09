from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="kazakh_rag_docs", alias="QDRANT_COLLECTION")
    qdrant_leaf_collection: str = Field(
        default="kazakh_rag_docs_leaf",
        alias="QDRANT_LEAF_COLLECTION",
    )
    qdrant_parent_collection: str = Field(
        default="kazakh_rag_docs_parent",
        alias="QDRANT_PARENT_COLLECTION",
    )
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    llm_model: str = Field(default="llama3.1:latest", alias="LLM_MODEL")
    embedding_model: str = Field(default="nomic-embed-text", alias="EMBEDDING_MODEL")
    top_k: int = Field(default=5, alias="TOP_K")
    max_context_chunks: int = Field(default=5, alias="MAX_CONTEXT_CHUNKS")
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    question_max_chars: int = Field(default=2000, alias="QUESTION_MAX_CHARS")
    allow_non_kazakh_input: bool = Field(default=True, alias="ALLOW_NON_KAZAKH_INPUT")
    debug_retrieval: bool = Field(default=False, alias="DEBUG_RETRIEVAL")
    min_search_score: float = Field(default=0.35, alias="MIN_SEARCH_SCORE")
    ollama_timeout_sec: int = Field(default=240, alias="OLLAMA_TIMEOUT_SEC")
    embed_timeout_sec: int = Field(default=120, alias="EMBED_TIMEOUT_SEC")
    documents_dir: Path = Path("data/docs")
    registry_db_path: Path = Field(default=Path("data/registry.sqlite3"), alias="REGISTRY_DB_PATH")
    no_answer_text: str = "Берілген құжаттардан нақты жауап табылмады."

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
        validate_by_name=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
