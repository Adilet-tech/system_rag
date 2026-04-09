from langdetect import detect

from app.core.config import Settings
from app.models.domain_models import LanguageCheckResult

KAZAKH_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")


class LanguageService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def evaluate_question(self, text: str) -> LanguageCheckResult:
        detected_language = self.detect_language(text)
        has_kazakh_chars = any(char in KAZAKH_CHARS for char in text)
        is_kazakh_like = self.is_kazakh_like(text, detected_language, has_kazakh_chars)
        is_allowed = self.settings.allow_non_kazakh_input or is_kazakh_like
        return LanguageCheckResult(
            detected_language=detected_language,
            has_kazakh_chars=has_kazakh_chars,
            is_kazakh_like=is_kazakh_like,
            is_allowed=is_allowed,
        )

    @staticmethod
    def detect_language(text: str) -> str:
        try:
            return detect(text)
        except Exception:
            return "unknown"

    @staticmethod
    def is_kazakh_like(text: str, detected_language: str, has_kazakh_chars: bool) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False

        if has_kazakh_chars:
            return True

        if detected_language == "kk":
            return True

        cyrillic_count = sum(
            1 for char in cleaned if "А" <= char <= "я" or char in "ЁёІіҢңҒғҮүҰұҚқӨөҺһ"
        )
        latin_count = sum(1 for char in cleaned if "a" <= char.lower() <= "z")
        return cyrillic_count > 0 and cyrillic_count >= latin_count * 2
