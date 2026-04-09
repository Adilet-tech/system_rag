from typing import Literal

from pydantic import BaseModel, Field

QueryIntent = Literal["factual", "structural", "compare", "multi_hop"]
PromptMode = Literal["factual", "article_explanation", "comparison", "multi_hop"]
SourceType = Literal["law", "faq", "policy", "manual", "press_release"]
DocumentStatus = Literal["uploaded", "indexed", "failed", "deleted", "superseded"]
EvidenceStatus = Literal["sufficient", "partial", "insufficient"]


class ParsedLeafUnit(BaseModel):
    position_key: str
    article_number: int | None = None
    clause_number: int | None = None
    subclause_number: int | None = None
    text: str


class ParsedParentUnit(BaseModel):
    position_key: str
    section_title: str | None = None
    article_number: int | None = None
    text: str
    leaf_units: list[ParsedLeafUnit] = Field(default_factory=list)


class ParsedLegalDocument(BaseModel):
    parent_units: list[ParsedParentUnit] = Field(default_factory=list)


class ParentChunk(BaseModel):
    point_id: str
    parent_article_id: str
    document_id: str
    document_version: str
    source_name: str
    content_type: str
    section_title: str | None = None
    article_number: int | None = None
    text: str
    content_hash: str
    ingested_at: str
    is_active: bool = True


class LeafChunk(BaseModel):
    point_id: str
    parent_article_id: str
    document_id: str
    document_version: str
    source_name: str
    content_type: str
    section_title: str | None = None
    article_number: int | None = None
    clause_number: int | None = None
    subclause_number: int | None = None
    text: str
    content_hash: str
    ingested_at: str
    is_active: bool = True


class RetrievedParentChunk(BaseModel):
    point_id: str
    parent_article_id: str
    document_id: str
    document_version: str
    source_name: str
    section_title: str | None = None
    article_number: int | None = None
    text: str
    score: float


class RetrievedLeafChunk(BaseModel):
    point_id: str
    parent_article_id: str
    document_id: str
    document_version: str
    source_name: str
    section_title: str | None = None
    article_number: int | None = None
    clause_number: int | None = None
    subclause_number: int | None = None
    text: str
    score: float


class QueryAnalysis(BaseModel):
    intent: QueryIntent
    article_numbers: list[int] = Field(default_factory=list)
    comparison_targets: list[int] = Field(default_factory=list)
    is_article_discovery: bool = False
    subqueries: list[str] = Field(default_factory=list)
    topic_groups: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    intent: QueryIntent = "factual"
    prompt_mode: PromptMode = "factual"
    retrieval_strategy: str = ""
    evidence_status: EvidenceStatus = "sufficient"
    article_numbers: list[int] = Field(default_factory=list)
    matched_article_numbers: list[int] = Field(default_factory=list)
    leaf_chunks: list[RetrievedLeafChunk] = Field(default_factory=list)
    parent_chunks: list[RetrievedParentChunk] = Field(default_factory=list)
    context: str = ""
    sources: list[str] = Field(default_factory=list)
    subqueries: list[str] = Field(default_factory=list)


class LanguageCheckResult(BaseModel):
    detected_language: str
    has_kazakh_chars: bool
    is_kazakh_like: bool
    is_allowed: bool


class IngestResult(BaseModel):
    status: Literal["indexed", "duplicate_skipped"]
    source: str
    document_id: str
    document_version: str
    chunks_indexed: int


class DocumentRecord(BaseModel):
    document_id: str
    title: str
    source_type: SourceType
    language: str
    file_name: str
    active_version: str | None = None
    status: DocumentStatus
    uploaded_at: str
    indexed_at: str | None = None
    deleted_at: str | None = None
    chunk_count: int = 0
    failed_reason: str | None = None


class DocumentVersionRecord(BaseModel):
    document_id: str
    document_version: str
    checksum: str
    file_name: str
    status: DocumentStatus
    chunk_count: int = 0
    uploaded_at: str
    indexed_at: str | None = None
    deleted_at: str | None = None
    failed_reason: str | None = None


class DocumentOperationResult(BaseModel):
    ingest: IngestResult
    document: DocumentRecord
    version: DocumentVersionRecord
