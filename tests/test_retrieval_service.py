import unittest

from app.core.config import Settings
from app.models.domain_models import RetrievedLeafChunk, RetrievedParentChunk
from app.services.query_analysis_service import QueryAnalysisService
from app.services.retrieval_service import RetrievalService


class FakeEmbeddingService:
    def embed_text(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeRepository:
    def __init__(self):
        self.leaf_search_responses: list[list[RetrievedLeafChunk]] = []
        self.parent_by_id: dict[str, RetrievedParentChunk] = {}
        self.parents_by_article: dict[int, list[RetrievedParentChunk]] = {}
        self.search_calls: list[dict] = []

    def search_leaf(
        self,
        vector: list[float],
        limit: int,
        score_threshold: float,
        article_number: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedLeafChunk]:
        self.search_calls.append(
            {
                "article_number": article_number,
                "document_id": document_id,
                "score_threshold": score_threshold,
            }
        )
        return self.leaf_search_responses.pop(0) if self.leaf_search_responses else []

    def get_parents_by_ids(self, parent_ids: list[str]) -> list[RetrievedParentChunk]:
        return [self.parent_by_id[parent_id] for parent_id in parent_ids if parent_id in self.parent_by_id]

    def list_active_parents_by_article(
        self,
        article_number: int,
        limit: int,
        document_id: str | None = None,
        source_name: str | None = None,
    ) -> list[RetrievedParentChunk]:
        chunks = self.parents_by_article.get(article_number, [])
        if document_id is not None:
            chunks = [chunk for chunk in chunks if chunk.document_id == document_id]
        if source_name is not None:
            chunks = [chunk for chunk in chunks if chunk.source_name == source_name]
        return chunks[:limit]


class RetrievalServiceTests(unittest.TestCase):
    def setUp(self):
        self.repository = FakeRepository()
        self.service = RetrievalService(
            settings=Settings(top_k=5, max_context_chunks=2, min_search_score=0.35),
            embedding_service=FakeEmbeddingService(),
            repository=self.repository,
            query_analysis_service=QueryAnalysisService(),
        )

    def test_structural_exact_query_prefers_parent_article_lookup(self):
        parent_chunk = RetrievedParentChunk(
            point_id="parent-3",
            parent_article_id="parent-3",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=3,
            text="3-бап\nМемлекет қызметінің қағидаттары.",
            score=1.0,
        )
        self.repository.parents_by_article[3] = [parent_chunk]

        result = self.service.retrieve("3 бап не туралы?")

        self.assertEqual(result.intent, "structural")
        self.assertEqual(result.matched_article_numbers, [3])
        self.assertEqual(result.parent_chunks[0].article_number, 3)
        self.assertIn("бап: 3", result.context)

    def test_structural_article_discovery_merges_semantic_leaf_hits_to_parent(self):
        leaf_chunk = RetrievedLeafChunk(
            point_id="leaf-9-1",
            parent_article_id="parent-9",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=9,
            clause_number=1,
            subclause_number=None,
            text="Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
            score=0.91,
        )
        parent_chunk = RetrievedParentChunk(
            point_id="parent-9",
            parent_article_id="parent-9",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=9,
            text="9-бап\n1. Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
            score=1.0,
        )
        self.repository.leaf_search_responses = [[leaf_chunk]]
        self.repository.parent_by_id = {"parent-9": parent_chunk}

        result = self.service.retrieve("қай бапта мемлекеттік тіл туралы айтылған?")

        self.assertEqual(result.intent, "structural")
        self.assertEqual(result.matched_article_numbers, [9])
        self.assertEqual(result.parent_chunks[0].article_number, 9)
        self.assertEqual(self.repository.search_calls[0]["article_number"], None)

    def test_compare_query_returns_two_labeled_parent_contexts(self):
        parent_9 = RetrievedParentChunk(
            point_id="parent-9",
            parent_article_id="parent-9",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=9,
            text="9-бап\nМемлекеттік тіл туралы норма.",
            score=1.0,
        )
        parent_23 = RetrievedParentChunk(
            point_id="parent-23",
            parent_article_id="parent-23",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="II бөлім. Құқықтар",
            article_number=23,
            text="23-бап\nСөз еркіндігі туралы норма.",
            score=1.0,
        )
        self.repository.parents_by_article[9] = [parent_9]
        self.repository.parents_by_article[23] = [parent_23]

        result = self.service.retrieve("9-бап пен 23-бапты салыстыр")

        self.assertEqual(result.intent, "compare")
        self.assertEqual([chunk.article_number for chunk in result.parent_chunks], [9, 23])
        self.assertIn("Нысан A", result.context)
        self.assertIn("Нысан B", result.context)

    def test_multi_hop_prefers_dominant_document_for_followup_subqueries(self):
        first_leaf = RetrievedLeafChunk(
            point_id="leaf-9-1",
            parent_article_id="parent-9",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=9,
            clause_number=1,
            subclause_number=None,
            text="Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
            score=0.93,
        )
        second_leaf = RetrievedLeafChunk(
            point_id="leaf-9-2",
            parent_article_id="parent-9",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=9,
            clause_number=2,
            subclause_number=None,
            text="Орыс тілі ресми түрде қолданылады.",
            score=0.88,
        )
        related_leaf = RetrievedLeafChunk(
            point_id="leaf-22-1",
            parent_article_id="parent-22",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="II бөлім. Құқықтар",
            article_number=22,
            clause_number=2,
            subclause_number=None,
            text="Әр адамның ана тілін қолдануға құқығы бар.",
            score=0.84,
        )
        self.repository.leaf_search_responses = [[first_leaf], [second_leaf, related_leaf], []]
        self.repository.parent_by_id = {
            "parent-9": RetrievedParentChunk(
                point_id="parent-9",
                parent_article_id="parent-9",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="I бөлім. Жалпы ережелер",
                article_number=9,
                text="9-бап\nТілдер туралы норма.",
                score=1.0,
            ),
            "parent-22": RetrievedParentChunk(
                point_id="parent-22",
                parent_article_id="parent-22",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="II бөлім. Құқықтар",
                article_number=22,
                text="22-бап\nАна тіліне құқық.",
                score=1.0,
            ),
        }

        result = self.service.retrieve(
            "егер мемлекеттік тіл қазақ тілі болса, неге орыс тілі де ресми қолданылады?"
        )

        self.assertEqual(result.intent, "multi_hop")
        self.assertGreaterEqual(len(result.parent_chunks), 1)
        self.assertEqual(self.repository.search_calls[1]["document_id"], "constitution")

    def test_multi_hop_language_question_filters_noise_and_keeps_anchor_article(self):
        anchor_leaf = RetrievedLeafChunk(
            point_id="leaf-7-1",
            parent_article_id="parent-7",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=7,
            clause_number=1,
            subclause_number=None,
            text="Қазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
            score=0.82,
        )
        noisy_leaf = RetrievedLeafChunk(
            point_id="leaf-90-1",
            parent_article_id="parent-90",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="VIII бөлім",
            article_number=90,
            clause_number=1,
            subclause_number=None,
            text="Парламент пен Үкімет туралы норма.",
            score=0.89,
        )
        self.repository.leaf_search_responses = [[anchor_leaf, noisy_leaf], [], []]
        self.repository.parent_by_id = {
            "parent-7": RetrievedParentChunk(
                point_id="parent-7",
                parent_article_id="parent-7",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="I бөлім. Жалпы ережелер",
                article_number=7,
                text="7-бап\nҚазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
                score=1.0,
            ),
            "parent-90": RetrievedParentChunk(
                point_id="parent-90",
                parent_article_id="parent-90",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="VIII бөлім",
                article_number=90,
                text="90-бап\nҚорытынды және өтпелі ережелер.",
                score=1.0,
            ),
        }

        result = self.service.retrieve(
            "Егер Конституцияда мемлекеттік тіл қазақ тілі деп көрсетілсе, орыс тілінің ресми қолданылуы қандай негізге сүйенеді?"
        )

        self.assertEqual(result.matched_article_numbers, [7])
        self.assertEqual([chunk.article_number for chunk in result.parent_chunks], [7])
        self.assertEqual([chunk.article_number for chunk in result.leaf_chunks], [7])

    def test_multi_hop_language_and_language_rights_question_keeps_two_anchor_articles(self):
        article_7_leaf = RetrievedLeafChunk(
            point_id="leaf-7-1",
            parent_article_id="parent-7",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=7,
            clause_number=1,
            subclause_number=None,
            text="Қазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
            score=0.88,
        )
        article_19_leaf = RetrievedLeafChunk(
            point_id="leaf-19-1",
            parent_article_id="parent-19",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="II бөлім. Адам және азамат",
            article_number=19,
            clause_number=2,
            subclause_number=None,
            text="Әркімнің ана тілін пайдалануға және қарым-қатынас тілін таңдауға құқығы бар.",
            score=0.77,
        )
        self.repository.leaf_search_responses = [
            [article_7_leaf],
            [article_7_leaf],
            [article_19_leaf],
            [],
        ]
        self.repository.parent_by_id = {
            "parent-7": RetrievedParentChunk(
                point_id="parent-7",
                parent_article_id="parent-7",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="I бөлім. Жалпы ережелер",
                article_number=7,
                text="7-бап\nҚазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
                score=1.0,
            ),
            "parent-19": RetrievedParentChunk(
                point_id="parent-19",
                parent_article_id="parent-19",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="II бөлім. Адам және азамат",
                article_number=19,
                text="19-бап\nӘркімнің ана тілін пайдалануға және қарым-қатынас тілін таңдауға құқығы бар.",
                score=1.0,
            ),
        }
        self.repository.parents_by_article[7] = [self.repository.parent_by_id["parent-7"]]
        self.repository.parents_by_article[19] = [self.repository.parent_by_id["parent-19"]]

        result = self.service.retrieve(
            "Конституция бойынша мемлекеттік тілдің мәртебесі, ресми қолданылатын тілдің жағдайы және әркімнің ана тілін пайдалануға құқығы қалай байланысады?"
        )

        self.assertEqual(result.evidence_status, "sufficient")
        self.assertEqual(result.matched_article_numbers, [7, 19])
        self.assertEqual([chunk.article_number for chunk in result.parent_chunks], [7, 19])

    def test_multi_hop_marks_partial_when_only_one_topic_group_is_found(self):
        article_7_leaf = RetrievedLeafChunk(
            point_id="leaf-7-1",
            parent_article_id="parent-7",
            document_id="constitution",
            document_version="v1",
            source_name="constitution_kz.md",
            section_title="I бөлім. Жалпы ережелер",
            article_number=7,
            clause_number=1,
            subclause_number=None,
            text="Қазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
            score=0.88,
        )
        self.repository.leaf_search_responses = [[article_7_leaf], [article_7_leaf], [], []]
        self.repository.parent_by_id = {
            "parent-7": RetrievedParentChunk(
                point_id="parent-7",
                parent_article_id="parent-7",
                document_id="constitution",
                document_version="v1",
                source_name="constitution_kz.md",
                section_title="I бөлім. Жалпы ережелер",
                article_number=7,
                text="7-бап\nҚазақстан Республикасындағы мемлекеттік тіл - қазақ тілі. Орыс тілі ресми түрде қолданылады.",
                score=1.0,
            ),
        }
        self.repository.parents_by_article[7] = [self.repository.parent_by_id["parent-7"]]
        self.repository.parents_by_article[19] = []

        result = self.service.retrieve(
            "Конституция бойынша мемлекеттік тілдің мәртебесі және әркімнің ана тілін пайдалануға құқығы қалай байланысады?"
        )

        self.assertEqual(result.evidence_status, "partial")
        self.assertEqual(result.matched_article_numbers, [7])
        self.assertIn("жеткілікті дәлел табылмады", result.context)
