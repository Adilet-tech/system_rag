from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http import models as rest

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.models.domain_models import (
    LeafChunk,
    ParentChunk,
    RetrievedLeafChunk,
    RetrievedParentChunk,
)

logger = get_logger(__name__)


class QdrantRepository:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = QdrantClient(url=settings.qdrant_url)

    def is_ready(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            logger.exception("qdrant_not_ready")
            return False

    def ensure_collections(self, vector_size: int) -> None:
        try:
            for collection_name in (
                self.settings.qdrant_leaf_collection,
                self.settings.qdrant_parent_collection,
            ):
                if not self.client.collection_exists(collection_name):
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=rest.VectorParams(
                            size=vector_size,
                            distance=rest.Distance.COSINE,
                        ),
                    )
        except Exception as exc:
            raise ExternalServiceError("Qdrant қолжетімсіз.") from exc

    def has_active_document_version(self, document_id: str, document_version: str) -> bool:
        if not self._collection_exists(self.settings.qdrant_parent_collection):
            return False

        records, _ = self._scroll(
            collection_name=self.settings.qdrant_parent_collection,
            scroll_filter=rest.Filter(
                must=[
                    rest.FieldCondition(
                        key="document_id", match=rest.MatchValue(value=document_id)
                    ),
                    rest.FieldCondition(
                        key="document_version", match=rest.MatchValue(value=document_version)
                    ),
                    rest.FieldCondition(key="is_active", match=rest.MatchValue(value=True)),
                ]
            ),
            limit=1,
        )
        return bool(records)

    def deactivate_document(self, document_id: str) -> None:
        for collection_name in (
            self.settings.qdrant_leaf_collection,
            self.settings.qdrant_parent_collection,
        ):
            if not self._collection_exists(collection_name):
                continue
            try:
                self.client.set_payload(
                    collection_name=collection_name,
                    payload={"is_active": False},
                    points=rest.FilterSelector(
                        filter=rest.Filter(
                            must=[
                                rest.FieldCondition(
                                    key="document_id", match=rest.MatchValue(value=document_id)
                                ),
                                rest.FieldCondition(
                                    key="is_active", match=rest.MatchValue(value=True)
                                ),
                            ]
                        )
                    ),
                    wait=True,
                )
            except Exception as exc:
                raise ExternalServiceError("Qdrant қолжетімсіз.") from exc

    def upsert_chunks(
        self,
        parent_chunks: list[ParentChunk],
        parent_vectors: list[list[float]],
        leaf_chunks: list[LeafChunk],
        leaf_vectors: list[list[float]],
    ) -> None:
        if not parent_chunks and not leaf_chunks:
            return

        vectors = parent_vectors or leaf_vectors
        self.ensure_collections(vector_size=len(vectors[0]))
        self._upsert_points(
            collection_name=self.settings.qdrant_parent_collection,
            chunks=parent_chunks,
            vectors=parent_vectors,
        )
        self._upsert_points(
            collection_name=self.settings.qdrant_leaf_collection,
            chunks=leaf_chunks,
            vectors=leaf_vectors,
        )

    def search_leaf(
        self,
        vector: list[float],
        limit: int,
        score_threshold: float,
        article_number: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedLeafChunk]:
        # Stage 2 contract: semantic retrieval is leaf-only. Parent collection is reserved for
        # exact metadata fetches and context expansion after leaf retrieval succeeds.
        if not self._collection_exists(self.settings.qdrant_leaf_collection):
            return []

        must_conditions = [
            rest.FieldCondition(key="is_active", match=rest.MatchValue(value=True))
        ]
        if article_number is not None:
            must_conditions.append(
                rest.FieldCondition(
                    key="article_number",
                    match=rest.MatchValue(value=article_number),
                )
            )
        if document_id is not None:
            must_conditions.append(
                rest.FieldCondition(
                    key="document_id",
                    match=rest.MatchValue(value=document_id),
                )
            )

        try:
            result = self.client.query_points(
                collection_name=self.settings.qdrant_leaf_collection,
                query=vector,
                query_filter=rest.Filter(must=must_conditions),
                limit=limit,
                with_payload=True,
                with_vectors=False,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            raise ExternalServiceError("Qdrant-тан іздеу сәтсіз аяқталды.") from exc

        return [self._map_leaf(point.payload or {}, float(point.score or 0.0), str(point.id)) for point in result.points]

    def list_active_parents_by_article(
        self,
        article_number: int,
        limit: int,
        document_id: str | None = None,
        source_name: str | None = None,
    ) -> list[RetrievedParentChunk]:
        # Parent collection is intentionally accessed only by metadata filters and id lookups.
        if not self._collection_exists(self.settings.qdrant_parent_collection):
            return []
        must_conditions = [
            rest.FieldCondition(key="is_active", match=rest.MatchValue(value=True))
        ]
        must_conditions.append(
            rest.FieldCondition(
                key="article_number",
                match=rest.MatchValue(value=article_number),
            )
        )
        if document_id is not None:
            must_conditions.append(
                rest.FieldCondition(key="document_id", match=rest.MatchValue(value=document_id))
            )
        if source_name is not None:
            must_conditions.append(
                rest.FieldCondition(key="source_name", match=rest.MatchValue(value=source_name))
            )

        records, _ = self._scroll(
            collection_name=self.settings.qdrant_parent_collection,
            scroll_filter=rest.Filter(must=must_conditions),
            limit=limit,
        )
        parents = [
            self._map_parent(record.payload or {}, 1.0, str(record.id))
            for record in records
        ]
        return sorted(
            parents,
            key=lambda item: (item.article_number is None, item.article_number or 0, item.source_name),
        )

    def get_parents_by_ids(self, parent_ids: list[str]) -> list[RetrievedParentChunk]:
        # Parent vectors are placeholders; parent records are fetched by ids, never by vector search.
        if not parent_ids or not self._collection_exists(self.settings.qdrant_parent_collection):
            return []

        try:
            records = self.client.retrieve(
                collection_name=self.settings.qdrant_parent_collection,
                ids=parent_ids,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise ExternalServiceError("Qdrant қолжетімсіз.") from exc

        return [self._map_parent(record.payload or {}, 1.0, str(record.id)) for record in records]

    def delete_by_document_id(self, document_id: str) -> None:
        for collection_name in (
            self.settings.qdrant_leaf_collection,
            self.settings.qdrant_parent_collection,
        ):
            if not self._collection_exists(collection_name):
                continue

            try:
                self.client.delete(
                    collection_name=collection_name,
                    points_selector=rest.FilterSelector(
                        filter=rest.Filter(
                            must=[
                                rest.FieldCondition(
                                    key="document_id", match=rest.MatchValue(value=document_id)
                                )
                            ]
                        )
                    ),
                    wait=True,
                )
            except Exception as exc:
                raise ExternalServiceError("Qdrant-тан құжатты өшіру сәтсіз аяқталды.") from exc

    def _upsert_points(
        self,
        collection_name: str,
        chunks: list[ParentChunk] | list[LeafChunk],
        vectors: list[list[float]],
    ) -> None:
        if not chunks:
            return

        points = [
            rest.PointStruct(id=chunk.point_id, vector=vector, payload=chunk.model_dump())
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        try:
            self.client.upsert(collection_name=collection_name, points=points, wait=True)
        except Exception as exc:
            raise ExternalServiceError("Qdrant-қа индекстеу сәтсіз аяқталды.") from exc

    def _scroll(self, collection_name: str, scroll_filter: rest.Filter, limit: int):
        try:
            return self.client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise ExternalServiceError("Qdrant қолжетімсіз.") from exc

    def _collection_exists(self, collection_name: str) -> bool:
        try:
            return self.client.collection_exists(collection_name)
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return False
            raise ExternalServiceError("Qdrant қолжетімсіз.") from exc
        except Exception as exc:
            raise ExternalServiceError("Qdrant қолжетімсіз.") from exc

    @staticmethod
    def _map_leaf(payload: dict, score: float, point_id: str) -> RetrievedLeafChunk:
        return RetrievedLeafChunk(
            point_id=point_id,
            parent_article_id=payload.get("parent_article_id", ""),
            document_id=payload.get("document_id", ""),
            document_version=payload.get("document_version", ""),
            source_name=payload.get("source_name", ""),
            section_title=payload.get("section_title"),
            article_number=payload.get("article_number"),
            clause_number=payload.get("clause_number"),
            subclause_number=payload.get("subclause_number"),
            text=payload.get("text", ""),
            score=score,
        )

    @staticmethod
    def _map_parent(payload: dict, score: float, point_id: str) -> RetrievedParentChunk:
        return RetrievedParentChunk(
            point_id=point_id,
            parent_article_id=payload.get("parent_article_id", point_id),
            document_id=payload.get("document_id", ""),
            document_version=payload.get("document_version", ""),
            source_name=payload.get("source_name", ""),
            section_title=payload.get("section_title"),
            article_number=payload.get("article_number"),
            text=payload.get("text", ""),
            score=score,
        )
