import tempfile
import unittest
import uuid
from pathlib import Path

from app.core.config import Settings
from app.models.domain_models import LeafChunk, ParentChunk
from app.services.ingestion_service import IngestionService


class FakeEmbeddingService:
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[float(index + 1)] * 3 for index, _ in enumerate(texts)]


class FakeRepository:
    def __init__(self):
        self.active_versions: set[tuple[str, str]] = set()
        self.deactivated: list[str] = []
        self.parent_chunks: list[ParentChunk] = []
        self.leaf_chunks: list[LeafChunk] = []

    def has_active_document_version(self, document_id: str, document_version: str) -> bool:
        return (document_id, document_version) in self.active_versions

    def deactivate_document(self, document_id: str) -> None:
        self.deactivated.append(document_id)

    def upsert_chunks(
        self,
        parent_chunks: list[ParentChunk],
        parent_vectors: list[list[float]],
        leaf_chunks: list[LeafChunk],
        leaf_vectors: list[list[float]],
    ) -> None:
        self.parent_chunks = parent_chunks
        self.leaf_chunks = leaf_chunks
        if parent_chunks:
            self.active_versions.add((parent_chunks[0].document_id, parent_chunks[0].document_version))


class IngestionServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = Settings(documents_dir=Path(self.temp_dir.name))
        self.repository = FakeRepository()
        self.embedding_service = FakeEmbeddingService()
        self.service = IngestionService(
            settings=self.settings,
            embedding_service=self.embedding_service,
            repository=self.repository,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ingest_creates_parent_and_leaf_chunks_with_legal_metadata(self):
        path = Path(self.temp_dir.name) / "constitution.md"
        path.write_text(
            "\n".join(
                [
                    "Қазақстан Республикасының Конституциясы",
                    "",
                    "I бөлім",
                    "Жалпы ережелер",
                    "",
                    "9-бап",
                    "",
                    "1. Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
                    "2. Орыс тілі ресми түрде қолданылады.",
                ]
            ),
            encoding="utf-8",
        )

        result = self.service.ingest_file(path)

        self.assertEqual(result.status, "indexed")
        self.assertEqual(len(self.repository.parent_chunks), 2)
        self.assertEqual(len(self.repository.leaf_chunks), 3)
        self.assertEqual(self.repository.parent_chunks[1].article_number, 9)
        self.assertEqual(self.repository.parent_chunks[1].section_title, "I бөлім. Жалпы ережелер")
        article_leaf = next(chunk for chunk in self.repository.leaf_chunks if chunk.article_number == 9)
        self.assertEqual(article_leaf.article_number, 9)
        self.assertEqual(article_leaf.clause_number, 1)
        self.assertEqual(len(self.embedding_service.calls), 1)
        self.assertEqual(len(self.embedding_service.calls[0]), len(self.repository.leaf_chunks))
        self.assertEqual(
            article_leaf.parent_article_id,
            self.repository.parent_chunks[1].parent_article_id,
        )
        uuid.UUID(self.repository.parent_chunks[1].point_id)
        uuid.UUID(article_leaf.point_id)

    def test_duplicate_ingest_skips_reindex(self):
        path = Path(self.temp_dir.name) / "constitution.md"
        path.write_text("1-бап\nМемлекеттік құрылым.", encoding="utf-8")

        first = self.service.ingest_file(path)
        second = self.service.ingest_file(path)

        self.assertEqual(first.status, "indexed")
        self.assertEqual(second.status, "duplicate_skipped")
        self.assertEqual(second.chunks_indexed, 0)

    def test_new_version_replaces_existing_document_in_both_collections(self):
        path = Path(self.temp_dir.name) / "constitution.md"
        path.write_text("1-бап\nБірінші нұсқа.", encoding="utf-8")
        first = self.service.ingest_file(path)
        path.write_text("1-бап\nЕкінші нұсқа өзгертілді.", encoding="utf-8")
        second = self.service.ingest_file(path)

        self.assertEqual(first.status, "indexed")
        self.assertEqual(second.status, "indexed")
        self.assertEqual(self.repository.deactivated.count("constitution"), 2)
