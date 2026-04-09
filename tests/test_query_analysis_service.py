import unittest

from app.services.query_analysis_service import QueryAnalysisService


class QueryAnalysisServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = QueryAnalysisService()

    def test_classifies_factual_query(self):
        result = self.service.analyze("мемлекеттік тіл қандай?")

        self.assertEqual(result.intent, "factual")
        self.assertEqual(result.article_numbers, [])

    def test_classifies_structural_exact_article_query(self):
        result = self.service.analyze("15-бапты түсіндір")

        self.assertEqual(result.intent, "structural")
        self.assertEqual(result.article_numbers, [15])

    def test_classifies_structural_article_discovery_query(self):
        result = self.service.analyze("қай бапта мемлекеттік тіл туралы айтылған?")

        self.assertEqual(result.intent, "structural")
        self.assertTrue(result.is_article_discovery)

    def test_classifies_compare_query(self):
        result = self.service.analyze("9-бап пен 23-бапты салыстыр")

        self.assertEqual(result.intent, "compare")
        self.assertEqual(result.comparison_targets, [9, 23])

    def test_classifies_multi_hop_query_and_builds_subqueries(self):
        result = self.service.analyze(
            "егер мемлекеттік тіл қазақ тілі болса, неге орыс тілі де ресми қолданылады?"
        )

        self.assertEqual(result.intent, "multi_hop")
        self.assertGreaterEqual(len(result.subqueries), 2)
        self.assertIn("Қазақстан Республикасының мемлекеттік тілі қазақ тілі", result.subqueries)
        self.assertIn("Орыс тілі ресми түрде қолданылады", result.subqueries)

    def test_detects_language_rights_topic_group(self):
        result = self.service.analyze(
            "Мемлекеттік тілдің мәртебесі мен әркімнің ана тілін пайдалануға құқығы қалай байланысады?"
        )

        self.assertEqual(result.intent, "multi_hop")
        self.assertIn("language_rights", result.topic_groups)
        self.assertIn(
            "Әркімнің ана тілін пайдалануға және қарым-қатынас тілін таңдауға құқығы бар",
            result.subqueries,
        )
