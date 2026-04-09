import unittest

from app.services.legal_citation_validator import LegalCitationValidator


class LegalCitationValidatorTests(unittest.TestCase):
    def setUp(self):
        self.validator = LegalCitationValidator()

    def test_marks_article_not_present_in_retrieval(self):
        answer = "Бұл жауапта 19-бап және 7-бап аталады."

        validated = self.validator.validate_and_fix_citations(
            answer=answer,
            matched_article_numbers=[7],
        )

        self.assertIn("19-бап [❌ контексте табылмады]", validated)
        self.assertIn("7-бап", validated)

    def test_fixes_norma_joq_contradiction_when_followed_by_citation(self):
        answer = "Бұл бөлікке норма жоқ.\n7-бапта былай делінген."

        validated = self.validator.validate_and_fix_citations(
            answer=answer,
            matched_article_numbers=[7],
        )

        self.assertIn("норма бар", validated.lower())

    def test_adds_fallback_conclusion_when_verdict_missing(self):
        answer = "4️⃣ ҚОРЫТЫНДЫ\nНақты түйін жоқ."

        validated = self.validator.validate_and_fix_citations(
            answer=answer,
            matched_article_numbers=[7, 19],
        )

        self.assertIn("дәлел жеткіліксіз", validated.lower())
