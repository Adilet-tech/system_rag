import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_document_management_service,
    get_embedding_service,
    get_language_service,
    get_llm_service,
    get_qdrant_repository,
    get_retrieval_service,
    get_settings,
)
from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.main import app
from app.models.domain_models import DocumentOperationResult, DocumentRecord, DocumentVersionRecord, IngestResult, LanguageCheckResult, RetrievalResult, RetrievedLeafChunk, RetrievedParentChunk


class FakeLanguageService:
    def __init__(self, allowed: bool = True, detected_language: str = "kk"):
        self.allowed = allowed
        self.detected_language = detected_language

    def evaluate_question(self, text: str) -> LanguageCheckResult:
        return LanguageCheckResult(
            detected_language=self.detected_language,
            has_kazakh_chars=True,
            is_kazakh_like=self.allowed,
            is_allowed=self.allowed,
        )


class FakeRetrievalService:
    def __init__(self, with_context: bool = True):
        self.with_context = with_context

    def retrieve(self, question: str) -> RetrievalResult:
        if not self.with_context:
            return RetrievalResult(
                intent="factual",
                prompt_mode="factual",
                retrieval_strategy="factual_semantic_leaf_to_parent",
                leaf_chunks=[],
                parent_chunks=[],
                context="",
                sources=[],
            )
        return RetrievalResult(
            intent="structural",
            prompt_mode="article_explanation",
            retrieval_strategy="structural_exact_parent",
            article_numbers=[9],
            matched_article_numbers=[9],
            leaf_chunks=[
                RetrievedLeafChunk(
                    point_id="leaf-9-1",
                    parent_article_id="parent-9",
                    document_id="doc",
                    document_version="ver",
                    source_name="source.md",
                    section_title="I бөлім. Жалпы ережелер",
                    article_number=9,
                    clause_number=1,
                    subclause_number=None,
                    text="Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
                    score=0.92,
                )
            ],
            parent_chunks=[
                RetrievedParentChunk(
                    point_id="parent-9",
                    parent_article_id="parent-9",
                    document_id="doc",
                    document_version="ver",
                    source_name="source.md",
                    section_title="I бөлім. Жалпы ережелер",
                    article_number=9,
                    text="9-бап\nҚазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
                    score=0.95,
                )
            ],
            context="[Дереккөз: source.md; бөлім: I бөлім. Жалпы ережелер; бап: 9]\n9-бап\nҚазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
            sources=["source.md"],
        )


class FakeLLMService:
    def __init__(self, answer: str = "Қазақстан Республикасының мемлекеттік тілі - қазақ тілі."):
        self.answer = answer
        self.called = False
        self.ready = True
        self.prompt_mode = None

    def generate_answer(self, question: str, context: str, prompt_mode: str = "factual") -> str:
        self.called = True
        self.prompt_mode = prompt_mode
        return self.answer

    def is_ready(self) -> bool:
        return self.ready


class FakeDocumentManagementService:
    def __init__(self, result: DocumentOperationResult | None = None, error: Exception | None = None):
        ingest_result = IngestResult(
            status="indexed",
            source="source.md",
            document_id="source",
            document_version="ver1",
            chunks_indexed=3,
        )
        document = DocumentRecord(
            document_id="source",
            title="Source",
            source_type="manual",
            language="kk",
            file_name="source.md",
            active_version="ver1",
            status="indexed",
            uploaded_at="2026-03-11T00:00:00+00:00",
            indexed_at="2026-03-11T00:00:01+00:00",
            chunk_count=3,
        )
        version = DocumentVersionRecord(
            document_id="source",
            document_version="ver1",
            checksum="ver1",
            file_name="source.md",
            status="indexed",
            chunk_count=3,
            uploaded_at="2026-03-11T00:00:00+00:00",
            indexed_at="2026-03-11T00:00:01+00:00",
        )
        self.result = result or DocumentOperationResult(ingest=ingest_result, document=document, version=version)
        self.error = error

    def ingest_upload(self, file_path: Path, original_file_name: str, title=None, source_type=None) -> DocumentOperationResult:
        if self.error:
            raise self.error
        return self.result

    def list_documents(self) -> list[DocumentRecord]:
        return [self.result.document]

    def get_document(self, document_id: str) -> DocumentRecord:
        return self.result.document

    def get_document_versions(self, document_id: str) -> list[DocumentVersionRecord]:
        return [self.result.version]

    def delete_document(self, document_id: str) -> DocumentRecord:
        deleted = self.result.document.model_copy(update={"status": "deleted", "deleted_at": "2026-03-11T00:01:00+00:00"})
        self.result = self.result.model_copy(update={"document": deleted})
        return deleted

    def reindex_document(self, document_id: str) -> DocumentOperationResult:
        return self.result


class FakeRepository:
    def __init__(self, ready: bool = True):
        self.ready = ready

    def is_ready(self) -> bool:
        return self.ready


class FakeEmbeddingForIngest:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def is_ready(self) -> bool:
        return True


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = Settings(
            _env_file=None,
            documents_dir=Path(self.temp_dir.name),
            debug_retrieval=False,
            allow_non_kazakh_input=True,
        )
        app.dependency_overrides.clear()
        app.dependency_overrides[get_settings] = lambda: self.settings
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.temp_dir.cleanup()

    def test_ask_happy_path(self):
        llm = FakeLLMService()
        app.dependency_overrides[get_language_service] = lambda: FakeLanguageService()
        app.dependency_overrides[get_retrieval_service] = lambda: FakeRetrievalService()
        app.dependency_overrides[get_llm_service] = lambda: llm

        response = self.client.post("/ask", json={"question": "Қазақстанның мемлекеттік тілі қандай?"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["sources"], ["source.md"])
        self.assertIn("request_id", body)
        self.assertTrue(llm.called)
        self.assertEqual(llm.prompt_mode, "article_explanation")

    def test_ask_debug_returns_stage2_trace_fields(self):
        self.settings = Settings(
            _env_file=None,
            documents_dir=Path(self.temp_dir.name),
            debug_retrieval=True,
        )
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_language_service] = lambda: FakeLanguageService()
        app.dependency_overrides[get_retrieval_service] = lambda: FakeRetrievalService()
        app.dependency_overrides[get_llm_service] = lambda: FakeLLMService()

        response = self.client.post("/ask", json={"question": "9-бап не туралы?"})

        self.assertEqual(response.status_code, 200)
        debug = response.json()["debug"]
        self.assertEqual(debug["intent"], "structural")
        self.assertEqual(debug["extracted_article_numbers"], [9])
        self.assertEqual(debug["matched_article_numbers"], [9])
        self.assertTrue(debug["retrieved_leaf_chunks"])
        self.assertTrue(debug["merged_parent_chunks"])

    def test_ask_non_kazakh_rejected_when_gate_disabled(self):
        self.settings = Settings(
            _env_file=None,
            documents_dir=Path(self.temp_dir.name),
            allow_non_kazakh_input=False,
        )
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_language_service] = lambda: FakeLanguageService(
            allowed=False, detected_language="en"
        )
        app.dependency_overrides[get_retrieval_service] = lambda: FakeRetrievalService()
        app.dependency_overrides[get_llm_service] = lambda: FakeLLMService()

        response = self.client.post("/ask", json={"question": "What is the state language?"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("request_id", response.json())

    def test_ask_no_results_skips_llm(self):
        llm = FakeLLMService()
        app.dependency_overrides[get_language_service] = lambda: FakeLanguageService()
        app.dependency_overrides[get_retrieval_service] = lambda: FakeRetrievalService(with_context=False)
        app.dependency_overrides[get_llm_service] = lambda: llm

        response = self.client.post("/ask", json={"question": "Қазақстанның астанасы?"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], self.settings.no_answer_text)
        self.assertFalse(llm.called)

    def test_ingest_happy_path(self):
        app.dependency_overrides[get_document_management_service] = lambda: FakeDocumentManagementService()

        response = self.client.post(
            "/ingest",
            files={"file": ("source.md", b"content", "text/markdown")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "indexed")

    def test_documents_ingest_accepts_optional_metadata(self):
        service = FakeDocumentManagementService()
        app.dependency_overrides[get_document_management_service] = lambda: service
        response = self.client.post(
            "/documents/ingest",
            files={
                "file": (
                    "guide.md",
                    "Guide body",
                    "text/markdown",
                )
            },
            data={"title": "Guide", "source_type": "manual"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["document_id"], "source")
        self.assertEqual(response.json()["versions"][0]["document_version"], "ver1")

    def test_ingest_unsupported_file(self):
        app.dependency_overrides[get_document_management_service] = lambda: FakeDocumentManagementService(
            error=BadRequestError("Қолдау көрсетілмейтін файл түрі: .docx")
        )

        response = self.client.post(
            "/ingest",
            files={"file": ("source.docx", b"content", "application/octet-stream")},
        )

        self.assertEqual(response.status_code, 400)

    def test_documents_list_and_detail(self):
        service = FakeDocumentManagementService()
        app.dependency_overrides[get_document_management_service] = lambda: service

        list_response = self.client.get("/documents")
        detail_response = self.client.get("/documents/source")

        self.assertEqual(list_response.status_code, 200)
        self.assertEqual(len(list_response.json()), 1)
        self.assertEqual(detail_response.status_code, 200)
        self.assertEqual(detail_response.json()["document_id"], "source")
        self.assertEqual(detail_response.json()["versions"][0]["checksum"], "ver1")

    def test_ui_page_renders_demo_sections(self):
        service = FakeDocumentManagementService()
        app.dependency_overrides[get_document_management_service] = lambda: service

        response = self.client.get("/ui")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        body = response.text
        self.assertIn('id="ask-form"', body)
        self.assertIn('id="upload-form"', body)
        self.assertIn('id="documents-list"', body)
        self.assertIn("/ui/static/demo.js", body)

    def test_documents_delete_and_reindex(self):
        service = FakeDocumentManagementService()
        app.dependency_overrides[get_document_management_service] = lambda: service

        delete_response = self.client.delete("/documents/source")
        reindex_response = self.client.post("/documents/source/reindex")

        self.assertEqual(delete_response.status_code, 200)
        self.assertEqual(delete_response.json()["status"], "deleted")
        self.assertEqual(reindex_response.status_code, 200)
        self.assertEqual(reindex_response.json()["document_id"], "source")

    def test_health_and_ready(self):
        llm = FakeLLMService()
        app.dependency_overrides[get_qdrant_repository] = lambda: FakeRepository(ready=True)
        app.dependency_overrides[get_llm_service] = lambda: llm
        app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingForIngest()

        health = self.client.get("/health")
        ready = self.client.get("/health/ready")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json()["status"], "ok")

    def test_ready_returns_503_when_dependency_down(self):
        llm = FakeLLMService()
        llm.ready = False
        app.dependency_overrides[get_qdrant_repository] = lambda: FakeRepository(ready=True)
        app.dependency_overrides[get_llm_service] = lambda: llm
        app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingForIngest()

        response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "not_ready")
