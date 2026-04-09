from app.core.config import Settings
from app.core.logging import get_logger, log_event
from app.models.domain_models import (
    QueryAnalysis,
    RetrievalResult,
    RetrievedLeafChunk,
    RetrievedParentChunk,
)
from app.repositories.qdrant_repository import QdrantRepository
from app.services.embedding_service import EmbeddingService
from app.services.query_analysis_service import QueryAnalysisService

logger = get_logger(__name__)
TOPIC_KEYWORDS_BY_GROUP = {
    "state_language": ("мемлекеттік тіл", "қазақ тілі", "государственный язык"),
    "official_language_usage": ("орыс тілі", "ресми", "ресми түрде", "язык"),
    "language_rights": (
        "ана тілі",
        "ана тілін",
        "өз тілін",
        "тілін пайдалануға",
        "тілін қолдануға",
        "қарым-қатынас тілін",
        "тілін таңдау",
    ),
}
ANCHOR_ARTICLES_BY_GROUP = {
    "state_language": {7},
    "official_language_usage": {7},
    "language_rights": {19},
}
MULTI_HOP_MAX_PARENTS = 3
MULTI_HOP_SCORE_GAP = 0.12


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        repository: QdrantRepository,
        query_analysis_service: QueryAnalysisService,
    ):
        self.settings = settings
        self.embedding_service = embedding_service
        self.repository = repository
        self.query_analysis_service = query_analysis_service

    def retrieve(self, question: str) -> RetrievalResult:
        analysis = self.query_analysis_service.analyze(question)
        if analysis.intent == "structural":
            result = self._retrieve_structural(question, analysis)
        elif analysis.intent == "compare":
            result = self._retrieve_compare(question, analysis)
        elif analysis.intent == "multi_hop":
            result = self._retrieve_multi_hop(question, analysis)
        else:
            result = self._retrieve_factual(question, analysis)

        log_event(
            logger,
            "info",
            "retrieval_completed",
            intent=result.intent,
            retrieval_strategy=result.retrieval_strategy,
            extracted_article_numbers=result.article_numbers,
            matched_article_numbers=result.matched_article_numbers,
            retrieved_source_ids=result.sources,
            number_of_parent_chunks=len(result.parent_chunks),
            number_of_leaf_chunks=len(result.leaf_chunks),
        )
        return result

    def _retrieve_factual(
        self, question: str, analysis: QueryAnalysis
    ) -> RetrievalResult:
        leaf_chunks = self._search_leaf(question)
        parent_chunks = self._merge_parent_chunks(leaf_chunks)
        return self._build_result(
            analysis=analysis,
            prompt_mode="factual",
            retrieval_strategy="factual_semantic_leaf_to_parent",
            leaf_chunks=leaf_chunks,
            parent_chunks=parent_chunks,
        )

    def _retrieve_structural(
        self, question: str, analysis: QueryAnalysis
    ) -> RetrievalResult:
        if analysis.article_numbers:
            article_number = analysis.article_numbers[0]
            parent_candidates = self.repository.list_active_parents_by_article(
                article_number=article_number,
                limit=max(self.settings.max_context_chunks * 2, 10),
            )
            leaf_chunks: list[RetrievedLeafChunk] = []
            retrieval_strategy = "structural_exact_parent"

            if len(parent_candidates) > 1:
                leaf_chunks = self._search_leaf(
                    question, article_number=article_number, score_threshold=0.0
                )
                dominant_document_id = self._dominant_document_id(leaf_chunks)
                if dominant_document_id:
                    filtered = [
                        chunk
                        for chunk in parent_candidates
                        if chunk.document_id == dominant_document_id
                    ]
                    if filtered:
                        parent_candidates = filtered

            parent_chunks = parent_candidates[:1]
            if not parent_chunks:
                leaf_chunks = leaf_chunks or self._search_leaf(
                    question,
                    article_number=article_number,
                    score_threshold=0.0,
                )
                parent_chunks = self._merge_parent_chunks(leaf_chunks, limit=1)
                retrieval_strategy = "structural_exact_fallback_semantic"

            return self._build_result(
                analysis=analysis,
                prompt_mode="article_explanation",
                retrieval_strategy=retrieval_strategy,
                leaf_chunks=leaf_chunks,
                parent_chunks=parent_chunks[:1],
            )

        leaf_chunks = self._search_leaf(question)
        parent_chunks = self._merge_parent_chunks(leaf_chunks)
        return self._build_result(
            analysis=analysis,
            prompt_mode="article_explanation",
            retrieval_strategy="structural_article_discovery",
            leaf_chunks=leaf_chunks,
            parent_chunks=parent_chunks,
        )

    def _retrieve_compare(
        self, question: str, analysis: QueryAnalysis
    ) -> RetrievalResult:
        targets = analysis.comparison_targets[:2]
        article_to_candidates = {
            article_number: self.repository.list_active_parents_by_article(
                article_number, limit=10
            )
            for article_number in targets
        }
        if not all(article_to_candidates.values()):
            return self._build_result(
                analysis=analysis,
                prompt_mode="comparison",
                retrieval_strategy="compare_exact_parent_missing",
                leaf_chunks=[],
                parent_chunks=[],
            )

        common_document_ids = set.intersection(
            *(
                set(chunk.document_id for chunk in candidates)
                for candidates in article_to_candidates.values()
            )
        )
        preferred_document_id = (
            sorted(common_document_ids)[0] if common_document_ids else None
        )

        selected_parents: list[RetrievedParentChunk] = []
        for article_number in targets:
            candidates = article_to_candidates[article_number]
            selected = next(
                (
                    candidate
                    for candidate in candidates
                    if preferred_document_id is None
                    or candidate.document_id == preferred_document_id
                ),
                candidates[0],
            )
            selected_parents.append(selected)

        return self._build_result(
            analysis=analysis,
            prompt_mode="comparison",
            retrieval_strategy="compare_exact_parent_pair",
            leaf_chunks=[],
            parent_chunks=selected_parents,
            compare_targets=targets,
        )

    def _retrieve_multi_hop(
        self, question: str, analysis: QueryAnalysis
    ) -> RetrievalResult:
        deduped_leafs: dict[str, RetrievedLeafChunk] = {}
        preferred_document_id: str | None = None
        topic_groups = analysis.topic_groups or self._infer_topic_groups(question)
        search_limit = max(self.settings.top_k * 3, self.settings.top_k)

        for index, subquery in enumerate(analysis.subqueries or [question]):
            leaf_hits = self._search_leaf(
                subquery,
                document_id=preferred_document_id,
                limit=search_limit,
            )
            if not leaf_hits and preferred_document_id is not None:
                leaf_hits = self._search_leaf(subquery, limit=search_limit)
            if index == 0:
                preferred_document_id = self._dominant_document_id(leaf_hits)
            for leaf_hit in leaf_hits:
                current = deduped_leafs.get(leaf_hit.point_id)
                if current is None or leaf_hit.score > current.score:
                    deduped_leafs[leaf_hit.point_id] = leaf_hit

        ordered_leaf_chunks = sorted(
            deduped_leafs.values(), key=lambda item: item.score, reverse=True
        )
        filtered_leaf_chunks = self._filter_multi_hop_leaf_chunks(
            question,
            ordered_leaf_chunks,
            topic_groups,
        )
        parent_chunks = self._merge_multi_hop_parent_chunks(
            question,
            filtered_leaf_chunks,
            topic_groups,
            preferred_document_id,
        )
        evidence_status, context_note = self._assess_multi_hop_evidence(
            topic_groups=topic_groups,
            parent_chunks=parent_chunks,
        )
        return self._build_result(
            analysis=analysis,
            prompt_mode="multi_hop",
            retrieval_strategy="multi_hop_decomposed_leaf_to_parent",
            leaf_chunks=filtered_leaf_chunks,
            parent_chunks=parent_chunks,
            evidence_status=evidence_status,
            context_note=context_note,
        )

    def _search_leaf(
        self,
        question: str,
        article_number: int | None = None,
        document_id: str | None = None,
        score_threshold: float | None = None,
        limit: int | None = None,
    ) -> list[RetrievedLeafChunk]:
        query_vector = self.embedding_service.embed_text(question)
        return self.repository.search_leaf(
            vector=query_vector,
            limit=self.settings.top_k if limit is None else limit,
            score_threshold=(
                self.settings.min_search_score
                if score_threshold is None
                else score_threshold
            ),
            article_number=article_number,
            document_id=document_id,
        )

    def _merge_parent_chunks(
        self,
        leaf_chunks: list[RetrievedLeafChunk],
        limit: int | None = None,
    ) -> list[RetrievedParentChunk]:
        score_by_parent: dict[str, float] = {}
        for chunk in leaf_chunks:
            score_by_parent[chunk.parent_article_id] = max(
                score_by_parent.get(chunk.parent_article_id, 0.0),
                chunk.score,
            )

        ordered_parent_ids = [
            parent_id
            for parent_id, _score in sorted(
                score_by_parent.items(), key=lambda item: item[1], reverse=True
            )
        ]
        if limit is None:
            limit = self.settings.max_context_chunks
        ordered_parent_ids = ordered_parent_ids[:limit]
        if not ordered_parent_ids:
            return []

        parent_lookup = {
            chunk.parent_article_id: chunk
            for chunk in self.repository.get_parents_by_ids(ordered_parent_ids)
        }
        merged: list[RetrievedParentChunk] = []
        for parent_id in ordered_parent_ids:
            parent_chunk = parent_lookup.get(parent_id)
            if not parent_chunk:
                continue
            merged.append(
                parent_chunk.model_copy(
                    update={"score": score_by_parent.get(parent_id, parent_chunk.score)}
                )
            )
        return merged

    def _merge_multi_hop_parent_chunks(
        self,
        question: str,
        leaf_chunks: list[RetrievedLeafChunk],
        topic_groups: list[str],
        preferred_document_id: str | None,
    ) -> list[RetrievedParentChunk]:
        parent_candidates = self._merge_parent_chunks(
            leaf_chunks,
            limit=min(self.settings.max_context_chunks, MULTI_HOP_MAX_PARENTS),
        )
        parent_candidates.extend(
            self._get_anchor_parent_candidates(topic_groups, preferred_document_id)
        )
        if not parent_candidates:
            return []

        deduped_candidates = list(
            {chunk.parent_article_id: chunk for chunk in parent_candidates}.values()
        )
        filtered = self._filter_multi_hop_parent_chunks(
            question,
            deduped_candidates,
            topic_groups,
        )
        if not filtered:
            return deduped_candidates[:1]
        return filtered[: min(self.settings.max_context_chunks, MULTI_HOP_MAX_PARENTS)]

    def _build_result(
        self,
        analysis: QueryAnalysis,
        prompt_mode,
        retrieval_strategy: str,
        leaf_chunks: list[RetrievedLeafChunk],
        parent_chunks: list[RetrievedParentChunk],
        compare_targets: list[int] | None = None,
        evidence_status: str = "sufficient",
        context_note: str = "",
    ) -> RetrievalResult:
        selected_leaf_chunks = leaf_chunks[: self.settings.top_k]
        selected_parent_chunks = parent_chunks[: self.settings.max_context_chunks]
        sources = list(
            dict.fromkeys(
                chunk.source_name
                for chunk in selected_parent_chunks
                if chunk.source_name
            )
        )
        matched_article_numbers = list(
            dict.fromkeys(
                chunk.article_number
                for chunk in selected_parent_chunks
                if chunk.article_number is not None
            )
        )
        context = self._build_context(
            selected_parent_chunks,
            compare_targets=compare_targets or [],
            context_note=context_note,
            evidence_status=evidence_status,
            topic_groups=analysis.topic_groups,
        )
        return RetrievalResult(
            intent=analysis.intent,
            prompt_mode=prompt_mode,
            retrieval_strategy=retrieval_strategy,
            evidence_status=evidence_status,
            article_numbers=analysis.article_numbers,
            matched_article_numbers=matched_article_numbers,
            leaf_chunks=selected_leaf_chunks,
            parent_chunks=selected_parent_chunks,
            context=context,
            sources=sources,
            subqueries=analysis.subqueries,
        )

    @staticmethod
    def _dominant_document_id(leaf_chunks: list[RetrievedLeafChunk]) -> str | None:
        if not leaf_chunks:
            return None
        scores: dict[str, float] = {}
        for chunk in leaf_chunks:
            scores[chunk.document_id] = scores.get(chunk.document_id, 0.0) + chunk.score
        return max(scores.items(), key=lambda item: item[1])[0]

    def _filter_multi_hop_leaf_chunks(
        self,
        question: str,
        leaf_chunks: list[RetrievedLeafChunk],
        topic_groups: list[str],
    ) -> list[RetrievedLeafChunk]:
        if not leaf_chunks:
            return []

        if not topic_groups:
            return leaf_chunks[: self.settings.top_k]

        boosted: list[RetrievedLeafChunk] = []
        for chunk in leaf_chunks:
            matched_groups = self._candidate_topic_groups(
                chunk.article_number, chunk.text
            )
            overlap = matched_groups.intersection(topic_groups)
            if not overlap:
                continue
            score_boost = 0.08 * len(overlap) + self._anchor_boost(
                chunk.article_number, overlap
            )
            boosted.append(
                chunk.model_copy(update={"score": chunk.score + score_boost})
            )

        if not boosted:
            return leaf_chunks[: self.settings.top_k]

        boosted.sort(key=lambda item: item.score, reverse=True)
        return self._select_diverse_leaf_chunks(
            boosted, topic_groups, limit=self.settings.top_k
        )

    def _filter_multi_hop_parent_chunks(
        self,
        question: str,
        parent_chunks: list[RetrievedParentChunk],
        topic_groups: list[str],
    ) -> list[RetrievedParentChunk]:
        if not topic_groups:
            return parent_chunks

        scored_parents: list[RetrievedParentChunk] = []
        for chunk in parent_chunks:
            matched_groups = self._candidate_topic_groups(
                chunk.article_number, chunk.text
            )
            overlap = matched_groups.intersection(topic_groups)
            if not overlap:
                continue
            score_boost = 0.12 * len(overlap) + self._anchor_boost(
                chunk.article_number, overlap
            )
            scored_parents.append(
                chunk.model_copy(update={"score": chunk.score + score_boost})
            )

        if not scored_parents:
            return []

        scored_parents.sort(key=lambda item: item.score, reverse=True)
        return self._select_diverse_parent_chunks(
            scored_parents,
            topic_groups,
            limit=min(self.settings.max_context_chunks, MULTI_HOP_MAX_PARENTS),
        )

    @staticmethod
    def _infer_topic_groups(question: str) -> list[str]:
        normalized = question.lower()
        groups: list[str] = []
        for group, keywords in TOPIC_KEYWORDS_BY_GROUP.items():
            if any(keyword in normalized for keyword in keywords):
                groups.append(group)
        return groups

    def _candidate_topic_groups(
        self, article_number: int | None, text: str
    ) -> set[str]:
        normalized = text.lower()
        groups = {
            group
            for group, keywords in TOPIC_KEYWORDS_BY_GROUP.items()
            if any(keyword in normalized for keyword in keywords)
        }
        if article_number is not None:
            for group, anchor_articles in ANCHOR_ARTICLES_BY_GROUP.items():
                if article_number in anchor_articles:
                    groups.add(group)
        return groups

    @staticmethod
    def _anchor_boost(article_number: int | None, groups: set[str]) -> float:
        if article_number is None:
            return 0.0
        boost = 0.0
        for group in groups:
            if article_number in ANCHOR_ARTICLES_BY_GROUP.get(group, set()):
                boost += 0.18
        return boost

    def _get_anchor_parent_candidates(
        self,
        topic_groups: list[str],
        preferred_document_id: str | None,
    ) -> list[RetrievedParentChunk]:
        candidates: list[RetrievedParentChunk] = []
        for group in topic_groups:
            for article_number in sorted(ANCHOR_ARTICLES_BY_GROUP.get(group, set())):
                candidates.extend(
                    self.repository.list_active_parents_by_article(
                        article_number=article_number,
                        limit=3,
                        document_id=preferred_document_id,
                    )
                )
        return candidates

    def _select_diverse_leaf_chunks(
        self,
        leaf_chunks: list[RetrievedLeafChunk],
        topic_groups: list[str],
        limit: int,
    ) -> list[RetrievedLeafChunk]:
        selected: list[RetrievedLeafChunk] = []
        covered_groups: set[str] = set()
        best_score = leaf_chunks[0].score

        for chunk in leaf_chunks:
            matched_groups = self._candidate_topic_groups(
                chunk.article_number, chunk.text
            ).intersection(topic_groups)
            if not matched_groups:
                continue
            if not covered_groups.issuperset(matched_groups) or not selected:
                selected.append(chunk)
                covered_groups.update(matched_groups)
            if len(selected) >= limit or covered_groups.issuperset(topic_groups):
                break

        if len(selected) < limit:
            for chunk in leaf_chunks:
                if chunk in selected:
                    continue
                if chunk.score < best_score - MULTI_HOP_SCORE_GAP:
                    continue
                selected.append(chunk)
                if len(selected) >= limit:
                    break
        return selected

    def _select_diverse_parent_chunks(
        self,
        parent_chunks: list[RetrievedParentChunk],
        topic_groups: list[str],
        limit: int,
    ) -> list[RetrievedParentChunk]:
        selected: list[RetrievedParentChunk] = []
        covered_groups: set[str] = set()
        best_score = parent_chunks[0].score

        for chunk in parent_chunks:
            matched_groups = self._candidate_topic_groups(
                chunk.article_number, chunk.text
            ).intersection(topic_groups)
            if not matched_groups:
                continue
            if not covered_groups.issuperset(matched_groups) or not selected:
                selected.append(chunk)
                covered_groups.update(matched_groups)
            if len(selected) >= limit or covered_groups.issuperset(topic_groups):
                break

        if len(selected) < limit:
            for chunk in parent_chunks:
                if chunk in selected:
                    continue
                if chunk.score < best_score - MULTI_HOP_SCORE_GAP:
                    continue
                selected.append(chunk)
                if len(selected) >= limit:
                    break
        return selected

    def _assess_multi_hop_evidence(
        self,
        topic_groups: list[str],
        parent_chunks: list[RetrievedParentChunk],
    ) -> tuple[str, str]:
        if not parent_chunks:
            return "insufficient", "Сұраққа тікелей қатысты баптар табылмады."
        if not topic_groups:
            return "sufficient", ""

        covered_groups: set[str] = set()
        for chunk in parent_chunks:
            covered_groups.update(
                self._candidate_topic_groups(chunk.article_number, chunk.text)
            )
        covered_groups = covered_groups.intersection(topic_groups)
        missing_groups = [
            group for group in topic_groups if group not in covered_groups
        ]
        if not missing_groups:
            return "sufficient", ""

        group_labels = {
            "state_language": "мемлекеттік тілдің мәртебесі",
            "official_language_usage": "ресми қолданылатын тілдің жағдайы",
            "language_rights": "ана тілін пайдалану құқығы",
        }
        missing_text = ", ".join(group_labels[group] for group in missing_groups)
        covered_text = ", ".join(
            group_labels[group] for group in topic_groups if group in covered_groups
        )
        if covered_groups:
            return (
                "partial",
                f"Контексте мына бөліктер бойынша дәлел бар: {covered_text}. "
                f"Ал мына бөлікке жеткілікті дәлел табылмады: {missing_text}.",
            )
        return (
            "insufficient",
            f"Сұрақтың мына бөлігіне жеткілікті дәлел табылмады: {missing_text}.",
        )

    def _build_context(
        self,
        parent_chunks: list[RetrievedParentChunk],
        compare_targets: list[int],
        context_note: str = "",
        evidence_status: str = "sufficient",
        topic_groups: list[str] | None = None,
    ) -> str:
        target_labels = {
            article_number: f"Нысан {'AB'[index]}"
            for index, article_number in enumerate(compare_targets[:2])
        }
        blocks: list[str] = []
        topic_groups = topic_groups or []

        status_labels = {
            "sufficient": "ЖЕТКІЛІКТІ",
            "partial": "ІШІНАРА",
            "insufficient": "ЖЕТКІЛІКСІЗ",
        }
        topic_labels = {
            "state_language": "мемлекеттік тілдің мәртебесі",
            "official_language_usage": "ресми қолданылатын тілдің жағдайы",
            "language_rights": "ана тілін пайдалануға құқық",
        }

        if evidence_status == "insufficient":
            blocks.append(
                "⚠️ ДӘЛЕЛДЕНУ СТАТУСЫ: ЖЕТКІЛІКСІЗ\n"
                "Контекст сұрақтың барлық бөлігіне толық жауап бермейді."
            )
        elif evidence_status == "partial":
            blocks.append(
                "⚠️ ДӘЛЕЛДЕНУ СТАТУСЫ: ІШІНАРА\n"
                "Контекст сұрақтың бір бөлігіне ғана жеткілікті дәлел береді."
            )
        else:
            blocks.append(
                "✅ ДӘЛЕЛДЕНУ СТАТУСЫ: ЖЕТКІЛІКТІ\n"
                "Контекст сұрақтың негізгі бөліктерін қамтиды."
            )

        if context_note:
            blocks.append(f"ЕСКЕРТУ:\n{context_note}")

        if topic_groups:
            rendered_topics = ", ".join(
                topic_labels.get(group, group) for group in topic_groups
            )
            blocks.append(f"СҰРАҚ ТАҚЫРЫПТАРЫ:\n{rendered_topics}")

        for idx, parent_chunk in enumerate(parent_chunks, 1):
            metadata = [f"Дереккөз: {parent_chunk.source_name}"]
            if parent_chunk.section_title:
                metadata.append(f"бөлім: {parent_chunk.section_title}")
            if parent_chunk.article_number is not None:
                metadata.append(f"бап: {parent_chunk.article_number}")

            label = ""
            if parent_chunk.article_number in target_labels:
                label = f"{target_labels[parent_chunk.article_number]}\n"

            norm_label = (
                f"НОРМА #{idx}\n" if len(parent_chunks) > 1 else "НЕГІЗГІ НОРМА\n"
            )

            blocks.append(
                f"{norm_label}[{'; '.join(metadata)}]\n{label}{parent_chunk.text}"
            )

        return "\n\n".join(blocks)
