import sqlite3
from pathlib import Path

from app.core.config import Settings
from app.models.domain_models import DocumentRecord, DocumentStatus, DocumentVersionRecord, SourceType


class DocumentRegistryRepository:
    def __init__(self, settings: Settings):
        self.db_path = settings.registry_db_path

    def ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    language TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    active_version TEXT,
                    status TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    indexed_at TEXT,
                    deleted_at TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    failed_reason TEXT
                );

                CREATE TABLE IF NOT EXISTS document_versions (
                    document_id TEXT NOT NULL,
                    document_version TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    indexed_at TEXT,
                    deleted_at TEXT,
                    failed_reason TEXT,
                    PRIMARY KEY (document_id, document_version),
                    FOREIGN KEY(document_id) REFERENCES documents(document_id)
                );
                """
            )

    def upsert_document(
        self,
        *,
        document_id: str,
        title: str,
        source_type: SourceType,
        language: str,
        file_name: str,
        status: DocumentStatus,
        uploaded_at: str,
    ) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    document_id,
                    title,
                    source_type,
                    language,
                    file_name,
                    active_version,
                    status,
                    uploaded_at,
                    indexed_at,
                    deleted_at,
                    chunk_count,
                    failed_reason
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, ?, NULL, NULL, 0, NULL)
                ON CONFLICT(document_id) DO UPDATE SET
                    title = excluded.title,
                    source_type = excluded.source_type,
                    language = excluded.language,
                    file_name = excluded.file_name,
                    status = excluded.status,
                    uploaded_at = excluded.uploaded_at,
                    deleted_at = NULL,
                    failed_reason = NULL
                """,
                (document_id, title, source_type, language, file_name, status, uploaded_at),
            )

    def create_or_update_version(
        self,
        *,
        document_id: str,
        document_version: str,
        checksum: str,
        file_name: str,
        status: DocumentStatus,
        uploaded_at: str,
    ) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO document_versions (
                    document_id,
                    document_version,
                    checksum,
                    file_name,
                    status,
                    chunk_count,
                    uploaded_at,
                    indexed_at,
                    deleted_at,
                    failed_reason
                )
                VALUES (?, ?, ?, ?, ?, 0, ?, NULL, NULL, NULL)
                ON CONFLICT(document_id, document_version) DO UPDATE SET
                    checksum = excluded.checksum,
                    file_name = excluded.file_name,
                    status = excluded.status,
                    uploaded_at = excluded.uploaded_at,
                    deleted_at = NULL,
                    failed_reason = NULL
                """,
                (document_id, document_version, checksum, file_name, status, uploaded_at),
            )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        self.ensure_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._map_document(row) if row is not None else None

    def get_active_version(self, document_id: str) -> DocumentVersionRecord | None:
        document = self.get_document(document_id)
        if document is None or document.active_version is None:
            return None
        return self.get_version(document_id, document.active_version)

    def get_version(self, document_id: str, document_version: str) -> DocumentVersionRecord | None:
        self.ensure_schema()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM document_versions
                WHERE document_id = ? AND document_version = ?
                """,
                (document_id, document_version),
            ).fetchone()
        return self._map_version(row) if row is not None else None

    def list_documents(self) -> list[DocumentRecord]:
        self.ensure_schema()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM documents
                ORDER BY COALESCE(indexed_at, uploaded_at) DESC, document_id ASC
                """
            ).fetchall()
        return [self._map_document(row) for row in rows]

    def list_versions(self, document_id: str) -> list[DocumentVersionRecord]:
        self.ensure_schema()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM document_versions
                WHERE document_id = ?
                ORDER BY uploaded_at DESC, document_version DESC
                """,
                (document_id,),
            ).fetchall()
        return [self._map_version(row) for row in rows]

    def mark_uploaded(
        self,
        *,
        document_id: str,
        document_version: str,
        title: str,
        source_type: SourceType,
        language: str,
        file_name: str,
        checksum: str,
        uploaded_at: str,
    ) -> None:
        self.upsert_document(
            document_id=document_id,
            title=title,
            source_type=source_type,
            language=language,
            file_name=file_name,
            status="uploaded",
            uploaded_at=uploaded_at,
        )
        self.create_or_update_version(
            document_id=document_id,
            document_version=document_version,
            checksum=checksum,
            file_name=file_name,
            status="uploaded",
            uploaded_at=uploaded_at,
        )

    def mark_indexed(
        self,
        *,
        document_id: str,
        document_version: str,
        chunk_count: int,
        indexed_at: str,
    ) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_versions
                SET status = 'superseded'
                WHERE document_id = ?
                  AND document_version <> ?
                  AND status = 'indexed'
                """,
                (document_id, document_version),
            )
            connection.execute(
                """
                UPDATE document_versions
                SET status = 'indexed',
                    chunk_count = ?,
                    indexed_at = ?,
                    deleted_at = NULL,
                    failed_reason = NULL
                WHERE document_id = ? AND document_version = ?
                """,
                (chunk_count, indexed_at, document_id, document_version),
            )
            connection.execute(
                """
                UPDATE documents
                SET active_version = ?,
                    status = 'indexed',
                    chunk_count = ?,
                    indexed_at = ?,
                    deleted_at = NULL,
                    failed_reason = NULL
                WHERE document_id = ?
                """,
                (document_version, chunk_count, indexed_at, document_id),
            )

    def mark_failed(self, *, document_id: str, document_version: str, failed_reason: str) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_versions
                SET status = 'failed',
                    failed_reason = ?
                WHERE document_id = ? AND document_version = ?
                """,
                (failed_reason, document_id, document_version),
            )
            connection.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    failed_reason = ?
                WHERE document_id = ?
                """,
                (failed_reason, document_id),
            )

    def mark_deleted(self, *, document_id: str, deleted_at: str) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE document_versions
                SET status = 'deleted',
                    deleted_at = ?,
                    failed_reason = NULL
                WHERE document_id = ?
                """,
                (deleted_at, document_id),
            )
            connection.execute(
                """
                UPDATE documents
                SET active_version = NULL,
                    status = 'deleted',
                    deleted_at = ?,
                    chunk_count = 0,
                    failed_reason = NULL
                WHERE document_id = ?
                """,
                (deleted_at, document_id),
            )

    def set_active_version(self, *, document_id: str, document_version: str) -> None:
        self.ensure_schema()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET active_version = ?
                WHERE document_id = ?
                """,
                (document_version, document_id),
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _map_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            title=row["title"],
            source_type=row["source_type"],
            language=row["language"],
            file_name=row["file_name"],
            active_version=row["active_version"],
            status=row["status"],
            uploaded_at=row["uploaded_at"],
            indexed_at=row["indexed_at"],
            deleted_at=row["deleted_at"],
            chunk_count=row["chunk_count"],
            failed_reason=row["failed_reason"],
        )

    @staticmethod
    def _map_version(row: sqlite3.Row) -> DocumentVersionRecord:
        return DocumentVersionRecord(
            document_id=row["document_id"],
            document_version=row["document_version"],
            checksum=row["checksum"],
            file_name=row["file_name"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            uploaded_at=row["uploaded_at"],
            indexed_at=row["indexed_at"],
            deleted_at=row["deleted_at"],
            failed_reason=row["failed_reason"],
        )
