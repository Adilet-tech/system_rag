import re

from app.models.domain_models import QueryAnalysis

ARTICLE_REFERENCE_RE = re.compile(r"(?i)(\d+)\s*-?\s*бап")
STRUCTURAL_DISCOVERY_RE = re.compile(r"(?i)\bқай\s+бап(?:та|тарда)?\b")

COMPARE_MARKERS = (
    "салыстыр",
    "айырмаш",
    "ұқсаст",
    "ұқсас",
)
MULTI_HOP_MARKERS = (
    "егер",
    "неге",
    "неліктен",
    "себебі",
    "сондай-ақ",
    "қай баптарда",
    "қалай байланысады",
    "толықтыра ма",
    "қайшы ма",
)
LANGUAGE_TOPIC_MARKERS = (
    "мемлекеттік тіл",
    "қазақ тілі",
    "орыс тілі",
    "ресми түрде",
    "ресми қолданылады",
    "тіл",
    "язык",
)
LANGUAGE_RIGHTS_MARKERS = (
    "ана тілі",
    "ана тілін",
    "өз тілін",
    "тілін пайдалануға",
    "тілін қолдануға",
    "қарым-қатынас тілін",
    "тілін таңдау",
)


class QueryAnalysisService:
    def analyze(self, question: str) -> QueryAnalysis:
        normalized = self._normalize(question)
        article_numbers = self._extract_article_numbers(normalized)
        has_compare_language = any(marker in normalized for marker in COMPARE_MARKERS)
        is_article_discovery = bool(STRUCTURAL_DISCOVERY_RE.search(normalized))
        topic_groups = self._detect_topic_groups(normalized)

        if len(article_numbers) >= 2 and has_compare_language:
            return QueryAnalysis(
                intent="compare",
                article_numbers=article_numbers,
                comparison_targets=article_numbers[:2],
                is_article_discovery=False,
                subqueries=[],
                topic_groups=topic_groups,
            )

        if article_numbers or is_article_discovery:
            return QueryAnalysis(
                intent="structural",
                article_numbers=article_numbers,
                comparison_targets=[],
                is_article_discovery=is_article_discovery,
                subqueries=[],
                topic_groups=topic_groups,
            )

        if self._looks_multi_hop(normalized):
            return QueryAnalysis(
                intent="multi_hop",
                article_numbers=article_numbers,
                comparison_targets=[],
                is_article_discovery=False,
                subqueries=self._build_subqueries(question),
                topic_groups=topic_groups,
            )

        return QueryAnalysis(
            intent="factual",
            article_numbers=article_numbers,
            comparison_targets=[],
            is_article_discovery=False,
            subqueries=[],
            topic_groups=topic_groups,
        )

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    @staticmethod
    def _extract_article_numbers(question: str) -> list[int]:
        numbers: list[int] = []
        for match in ARTICLE_REFERENCE_RE.finditer(question):
            number = int(match.group(1))
            if number not in numbers:
                numbers.append(number)
        return numbers

    def _looks_multi_hop(self, question: str) -> bool:
        if any(marker in question for marker in MULTI_HOP_MARKERS):
            return True
        return " және " in question and len(question.split()) >= 6

    def _build_subqueries(self, question: str) -> list[str]:
        original = question.strip()
        parts: list[str] = []
        normalized = self._normalize(question)

        article_numbers = self._extract_article_numbers(normalized)
        for article_number in article_numbers:
            parts.append(f"{article_number}-бап")

        parts.extend(self._build_topic_subqueries(original, normalized))

        split_patterns = [
            r"(?i)\bегер\b",
            r"(?i)\bнеге\b",
            r"(?i)\bнеліктен\b",
            r"(?i)\bсебебі\b",
            r"(?i)\bсондай-ақ\b",
            r",",
            r"(?i)\bжәне\b",
        ]
        candidate_fragments = [original]
        for pattern in split_patterns:
            next_fragments: list[str] = []
            for fragment in candidate_fragments:
                split_result = re.split(pattern, fragment)
                next_fragments.extend(split_result if len(split_result) > 1 else [fragment])
            candidate_fragments = next_fragments

        for fragment in candidate_fragments:
            cleaned = self._clean_fragment(fragment)
            if cleaned:
                parts.append(cleaned)

        parts.append(original)

        deduped: list[str] = []
        for part in parts:
            if part not in deduped:
                deduped.append(part)
            if len(deduped) == 3:
                break
        return deduped

    def _build_topic_subqueries(self, question: str, normalized: str) -> list[str]:
        topic_groups = self._detect_topic_groups(normalized)
        if not topic_groups:
            return []

        subqueries: list[str] = []
        if "state_language" in topic_groups:
            subqueries.append("Қазақстан Республикасының мемлекеттік тілі қазақ тілі")
        if "official_language_usage" in topic_groups:
            subqueries.append("Орыс тілі ресми түрде қолданылады")
        if "language_rights" in topic_groups:
            subqueries.append(
                "Әркімнің ана тілін пайдалануға және қарым-қатынас тілін таңдауға құқығы бар"
            )
        if "қайшы" in normalized or "қайшы келе ме" in normalized:
            subqueries.append("Мемлекеттік тілдің мәртебесі мен орыс тілінің ресми қолданылуы")
        if not subqueries:
            subqueries.append("Тіл туралы конституциялық норма")
        return subqueries

    def _detect_topic_groups(self, normalized: str) -> list[str]:
        groups: list[str] = []
        if "мемлекеттік тіл" in normalized or "қазақ тілі" in normalized:
            groups.append("state_language")
        if "орыс тілі" in normalized or "ресми" in normalized:
            groups.append("official_language_usage")
        if any(marker in normalized for marker in LANGUAGE_RIGHTS_MARKERS):
            groups.append("language_rights")
        return groups

    @staticmethod
    def _clean_fragment(fragment: str) -> str:
        cleaned = fragment.strip(" ?!.,;:-")
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned if len(cleaned) >= 6 else ""
