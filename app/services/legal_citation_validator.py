import re


class LegalCitationValidator:
    """Post-generation cleanup for legal answers grounded in retrieved articles."""

    NO_NORM_PATTERN = re.compile(
        r"(норма\s+жоқ|дәл\s+қатысты\s+норма\s+жоқ)", re.IGNORECASE
    )
    VERDICT_PATTERN = re.compile(
        r"(толықтырады|қайшы\s+емес|қайшы|дәлел\s+жеткіліксіз)", re.IGNORECASE
    )

    def validate_and_fix_citations(
        self,
        answer: str,
        matched_article_numbers: list[int],
    ) -> str:
        normalized = answer.strip()
        if not normalized:
            return answer

        normalized = self._mark_hallucinated_articles(
            normalized, matched_article_numbers
        )
        normalized = self._fix_norm_absence_contradictions(
            normalized, matched_article_numbers
        )
        normalized = self._soften_empty_verdict(normalized)
        return normalized

    def _mark_hallucinated_articles(
        self, answer: str, matched_article_numbers: list[int]
    ) -> str:
        """Mark citations to articles not in matched retrieval."""
        allowed = set(matched_article_numbers)
        if not allowed:
            return answer

        # Look for explicit patterns: "NUMBER-бап", "NUMBER бап"
        # More conservative: only mark if article is explicitly cited
        pattern = re.compile(
            r"\b(\d+)(?:-бап\b|-баптың|-бапқа|-баптан|-бапты|-бапта|\s+бап\b)"
        )

        def replace_hallucinated(match):
            article_num = int(match.group(1))
            if article_num in allowed:
                return match.group(0)  # Keep it
            # Mark as not in context
            return f"{match.group(0)} [❌ контексте табылмады]"

        return pattern.sub(replace_hallucinated, answer)

    def _fix_norm_absence_contradictions(
        self, answer: str, matched_article_numbers: list[int]
    ) -> str:
        if not matched_article_numbers:
            return answer

        lines = answer.splitlines()
        fixed_lines: list[str] = []
        for index, line in enumerate(lines):
            if not self.NO_NORM_PATTERN.search(line):
                fixed_lines.append(line)
                continue

            lookahead = "\n".join(lines[index : min(index + 4, len(lines))])
            cited_articles = self._extract_article_numbers(lookahead)
            if any(article in matched_article_numbers for article in cited_articles):
                line = self.NO_NORM_PATTERN.sub("норма бар", line)
                line = line.replace("норма бар.", "норма бар:")
            fixed_lines.append(line)
        return "\n".join(fixed_lines)

    def _soften_empty_verdict(self, answer: str) -> str:
        if "ҚОРЫТЫНДЫ" not in answer.upper():
            return answer
        if self.VERDICT_PATTERN.search(answer):
            return answer

        return (
            f"{answer}\n\n"
            "Қорытынды: контекстке сүйенген нақты құқықтық баға үшін дәлел жеткіліксіз."
        )

    def _extract_article_numbers(self, text: str) -> list[int]:
        """Extract article numbers from text."""
        numbers: list[int] = []
        # Pattern: "NUMBER-бап" or "NUMBER бап"
        pattern = re.compile(
            r"\b(\d+)(?:-бап\b|-баптың|-бапқа|-баптан|-бапты|-бапта|\s+бап\b)"
        )
        for match in pattern.finditer(text):
            try:
                num = int(match.group(1))
                if num not in numbers:
                    numbers.append(num)
            except (ValueError, IndexError):
                pass
        return numbers

    @staticmethod
    def _safe_article_number(value: str) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
