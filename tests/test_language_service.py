import unittest

from app.core.config import Settings
from app.services.language_service import LanguageService


class LanguageServiceTests(unittest.TestCase):
    def test_kazakh_text_allowed_when_gate_disabled(self):
        service = LanguageService(Settings(_env_file=None, allow_non_kazakh_input=False))

        result = service.evaluate_question("Қазақстан Республикасының мемлекеттік тілі қандай?")

        self.assertTrue(result.is_allowed)
        self.assertTrue(result.is_kazakh_like)

    def test_non_kazakh_text_rejected_when_gate_disabled(self):
        service = LanguageService(Settings(_env_file=None, allow_non_kazakh_input=False))

        result = service.evaluate_question("What is the state language?")

        self.assertFalse(result.is_allowed)

    def test_non_kazakh_text_allowed_when_gate_enabled(self):
        service = LanguageService(Settings(_env_file=None, allow_non_kazakh_input=True))

        result = service.evaluate_question("What is the state language?")

        self.assertTrue(result.is_allowed)
