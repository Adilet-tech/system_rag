import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.models.domain_models import IngestResult
from app.repositories.document_registry_repository import DocumentRegistryRepository
from app.services.document_management_service import DocumentManagementService
from app.services.ingestion_service import IngestionService
from app.utils.file_parsers import parse_document


class FakeQdrantRepository:
    def __init__(self):
        self.deleted_document_ids: list[str] = []

    def delete_by_document_id(self, document_id: str) -> None:
        self.deleted_document_ids.append(document_id)


class FakeIngestionService:
    def __init__(self):
        self.indexed_versions: set[tuple[str, str]] = set()
        self.chunks_by_version: dict[str, int] = {}
        self.fail_next: Exception | None = None

    def ingest_file(self, path: Path):
        if self.fail_next is not None:
            exc = self.fail_next
            self.fail_next = None
            raise exc

        text, _ = parse_document(path)
        document_id = IngestionService._build_document_id(path.name)
        document_version = sha256(text.encode("utf-8")).hexdigest()
        if (document_id, document_version) in self.indexed_versions:
            return IngestResult(
                status="duplicate_skipped",
                source=path.name,
                document_id=document_id,
                document_version=document_version,
                chunks_indexed=0,
            )

        self.indexed_versions.add((document_id, document_version))
        chunk_count = max(1, len([line for line in text.splitlines() if line.strip()]))
        self.chunks_by_version[document_version] = chunk_count
        return IngestResult(
            status="indexed",
            source=path.name,
            document_id=document_id,
            document_version=document_version,
            chunks_indexed=chunk_count,
        )


class DocumentManagementServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        base_path = Path(self.temp_dir.name)
        self.settings = Settings(
            _env_file=None,
            documents_dir=base_path / "docs",
            registry_db_path=base_path / "registry.sqlite3",
        )
        self.registry = DocumentRegistryRepository(settings=self.settings)
        self.ingestion = FakeIngestionService()
        self.qdrant = FakeQdrantRepository()
        self.service = DocumentManagementService(
            settings=self.settings,
            registry_repository=self.registry,
            ingestion_service=self.ingestion,
            qdrant_repository=self.qdrant,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_first_ingest_creates_document_and_version_rows(self):
        upload_path = self._write_upload(
            "constitution_kz.md",
            "Қазақстан Республикасының Конституциясы\n\n1-бап\nМемлекет.\n",
        )

        result = self.service.ingest_upload(upload_path, "constitution_kz.md")

        self.assertEqual(result.ingest.status, "indexed")
        self.assertEqual(result.document.document_id, "constitution_kz")
        self.assertEqual(result.document.source_type, "law")
        self.assertEqual(result.document.status, "indexed")
        self.assertEqual(result.version.status, "indexed")
        self.assertTrue((self.settings.documents_dir / "constitution_kz.md").exists())

    def test_duplicate_checksum_preserves_active_version(self):
        first_upload = self._write_upload("constitution_kz.md", "1-бап\nБірінші мәтін.\n")
        first = self.service.ingest_upload(first_upload, "constitution_kz.md")

        second_upload = self._write_upload("constitution_kz.md", "1-бап\nБірінші мәтін.\n")
        second = self.service.ingest_upload(second_upload, "constitution_kz.md")

        self.assertEqual(first.document.active_version, second.document.active_version)
        self.assertEqual(second.ingest.status, "duplicate_skipped")
        self.assertEqual(len(self.service.get_document_versions("constitution_kz")), 1)

    def test_new_version_supersedes_previous_version(self):
        first_upload = self._write_upload("constitution_kz.md", "1-бап\nБірінші мәтін.\n")
        first = self.service.ingest_upload(first_upload, "constitution_kz.md")

        second_upload = self._write_upload("constitution_kz.md", "1-бап\nЕкінші мәтін.\n")
        second = self.service.ingest_upload(second_upload, "constitution_kz.md")

        versions = {version.document_version: version for version in self.service.get_document_versions("constitution_kz")}
        self.assertEqual(versions[first.version.document_version].status, "superseded")
        self.assertEqual(versions[second.version.document_version].status, "indexed")
        self.assertEqual(self.service.get_document("constitution_kz").active_version, second.version.document_version)

    def test_failed_ingest_marks_registry_failed_and_keeps_previous_active_version(self):
        first_upload = self._write_upload("constitution_kz.md", "1-бап\nБірінші мәтін.\n")
        first = self.service.ingest_upload(first_upload, "constitution_kz.md")

        self.ingestion.fail_next = BadRequestError("Құжатты индекстеу сәтсіз аяқталды.")
        failed_upload = self._write_upload("constitution_kz.md", "1-бап\nҮшінші мәтін.\n")
        with self.assertRaises(BadRequestError):
            self.service.ingest_upload(failed_upload, "constitution_kz.md")

        document = self.service.get_document("constitution_kz")
        self.assertEqual(document.status, "failed")
        self.assertEqual(document.active_version, first.version.document_version)
        failed_versions = [version for version in self.service.get_document_versions("constitution_kz") if version.status == "failed"]
        self.assertEqual(len(failed_versions), 1)
        self.assertIn("сәтсіз", failed_versions[0].failed_reason or "")

    def test_delete_removes_qdrant_records_and_source_file(self):
        upload_path = self._write_upload("constitution_kz.md", "1-бап\nМәтін.\n")
        self.service.ingest_upload(upload_path, "constitution_kz.md")

        deleted = self.service.delete_document("constitution_kz")

        self.assertEqual(deleted.status, "deleted")
        self.assertEqual(self.qdrant.deleted_document_ids, ["constitution_kz"])
        self.assertFalse((self.settings.documents_dir / "constitution_kz.md").exists())

    def test_reindex_uses_stored_file_and_creates_new_version_when_content_changed(self):
        upload_path = self._write_upload("constitution_kz.md", "1-бап\nБірінші мәтін.\n")
        first = self.service.ingest_upload(upload_path, "constitution_kz.md")

        stored_file = self.settings.documents_dir / "constitution_kz.md"
        stored_file.write_text("1-бап\nЖаңартылған мәтін.\n", encoding="utf-8")

        second = self.service.reindex_document("constitution_kz")

        self.assertEqual(second.ingest.status, "indexed")
        self.assertNotEqual(second.version.document_version, first.version.document_version)
        self.assertEqual(self.service.get_document("constitution_kz").active_version, second.version.document_version)

    def _write_upload(self, file_name: str, text: str) -> Path:
        upload_dir = Path(self.temp_dir.name) / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / file_name
        path.write_text(text, encoding="utf-8")
        return path
