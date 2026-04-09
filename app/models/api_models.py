from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(default="")


class AskDebugInfo(BaseModel):
    language_detected: str | None = None
    intent: str | None = None
    retrieval_strategy: str | None = None
    evidence_status: str | None = None
    extracted_article_numbers: list[int] = Field(default_factory=list)
    matched_article_numbers: list[int] = Field(default_factory=list)
    retrieved_chunks: list[str] = Field(default_factory=list)
    retrieved_leaf_chunks: list[str] = Field(default_factory=list)
    merged_parent_chunks: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    model: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    request_id: str
    debug: AskDebugInfo | None = None


class IngestResponse(BaseModel):
    status: Literal["indexed", "duplicate_skipped"]
    source: str
    document_id: str
    document_version: str
    chunks_indexed: int
    request_id: str


class DocumentVersionResponse(BaseModel):
    document_id: str
    document_version: str
    checksum: str
    file_name: str
    status: Literal["uploaded", "indexed", "failed", "deleted", "superseded"]
    chunk_count: int
    uploaded_at: str
    indexed_at: str | None = None
    deleted_at: str | None = None
    failed_reason: str | None = None


class DocumentSummaryResponse(BaseModel):
    document_id: str
    title: str
    source_type: Literal["law", "faq", "policy", "manual", "press_release"]
    language: str
    file_name: str
    active_version: str | None = None
    status: Literal["uploaded", "indexed", "failed", "deleted", "superseded"]
    chunk_count: int
    uploaded_at: str
    indexed_at: str | None = None
    deleted_at: str | None = None
    failed_reason: str | None = None


class DocumentDetailResponse(DocumentSummaryResponse):
    versions: list[DocumentVersionResponse] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    request_id: str


class ReadyResponse(BaseModel):
    status: str
    qdrant: bool
    ollama: bool
    request_id: str
