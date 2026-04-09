import tempfile
import unittest
from pathlib import Path

from app.core.config import Settings
from app.repositories.document_registry_repository import DocumentRegistryRepository


class DocumentRegistryRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = Settings(
            documents_dir=Path(self.temp_dir.name) / "docs",
            registry_db_path=Path(self.temp_dir.name) / "registry.sqlite3",
        )
        self.repository = DocumentRegistryRepository(settings=self.settings)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_mark_uploaded_and_indexed_creates_document_and_version(self):
        self.repository.mark_uploaded(
            document_id="constitution_kz",
            document_version="ver1",
            title="Қазақстан Республикасының Конституциясы",
            source_type="law",
            language="kk",
            file_name="constitution_kz.md",
            checksum="ver1",
            uploaded_at="2026-03-11T00:00:00+00:00",
        )
        self.repository.mark_indexed(
            document_id="constitution_kz",
            document_version="ver1",
            chunk_count=522,
            indexed_at="2026-03-11T00:01:00+00:00",
        )

        document = self.repository.get_document("constitution_kz")
        version = self.repository.get_version("constitution_kz", "ver1")

        self.assertIsNotNone(document)
        self.assertIsNotNone(version)
        assert document is not None
        assert version is not None
        self.assertEqual(document.active_version, "ver1")
        self.assertEqual(document.status, "indexed")
        self.assertEqual(document.chunk_count, 522)
        self.assertEqual(version.status, "indexed")
        self.assertEqual(version.chunk_count, 522)

    def test_new_active_version_supersedes_previous_indexed_version(self):
        self.repository.mark_uploaded(
            document_id="constitution_kz",
            document_version="ver1",
            title="Конституция",
            source_type="law",
            language="kk",
            file_name="constitution_kz.md",
            checksum="ver1",
            uploaded_at="2026-03-11T00:00:00+00:00",
        )
        self.repository.mark_indexed(
            document_id="constitution_kz",
            document_version="ver1",
            chunk_count=100,
            indexed_at="2026-03-11T00:01:00+00:00",
        )
        self.repository.mark_uploaded(
            document_id="constitution_kz",
            document_version="ver2",
            title="Конституция",
            source_type="law",
            language="kk",
            file_name="constitution_kz.md",
            checksum="ver2",
            uploaded_at="2026-03-11T00:02:00+00:00",
        )
        self.repository.mark_indexed(
            document_id="constitution_kz",
            document_version="ver2",
            chunk_count=110,
            indexed_at="2026-03-11T00:03:00+00:00",
        )

        old_version = self.repository.get_version("constitution_kz", "ver1")
        new_version = self.repository.get_active_version("constitution_kz")

        assert old_version is not None
        assert new_version is not None
        self.assertEqual(old_version.status, "superseded")
        self.assertEqual(new_version.document_version, "ver2")
        self.assertEqual(new_version.status, "indexed")

    def test_mark_failed_and_deleted_update_lifecycle_state(self):
        self.repository.mark_uploaded(
            document_id="constitution_kz",
            document_version="ver1",
            title="Конституция",
            source_type="law",
            language="kk",
            file_name="constitution_kz.md",
            checksum="ver1",
            uploaded_at="2026-03-11T00:00:00+00:00",
        )
        self.repository.mark_failed(
            document_id="constitution_kz",
            document_version="ver1",
            failed_reason="embedding failure",
        )
        failed_document = self.repository.get_document("constitution_kz")
        failed_version = self.repository.get_version("constitution_kz", "ver1")
        assert failed_document is not None
        assert failed_version is not None
        self.assertEqual(failed_document.status, "failed")
        self.assertEqual(failed_version.failed_reason, "embedding failure")

        self.repository.mark_deleted(
            document_id="constitution_kz",
            deleted_at="2026-03-11T00:05:00+00:00",
        )
        deleted_document = self.repository.get_document("constitution_kz")
        deleted_version = self.repository.get_version("constitution_kz", "ver1")
        assert deleted_document is not None
        assert deleted_version is not None
        self.assertEqual(deleted_document.status, "deleted")
        self.assertIsNone(deleted_document.active_version)
        self.assertEqual(deleted_version.status, "deleted")
