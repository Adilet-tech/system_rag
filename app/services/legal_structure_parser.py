import re

from app.models.domain_models import ParsedLeafUnit, ParsedLegalDocument, ParsedParentUnit

SECTION_RE = re.compile(
    r"^(?P<label>[IVXLCDMІVXLCDM]+)\s+бөлім(?:\s*[.\-–—:]?\s*(?P<title>.+))?$",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(
    r"^(?P<number>\d+)\s*-\s*бап(?:\s*[.\-–—:]?\s*(?P<title>.+))?$",
    re.IGNORECASE,
)
CLAUSE_RE = re.compile(r"^(?P<number>\d+)\.\s*(?P<text>.*)$")
SUBCLAUSE_RE = re.compile(r"^(?P<number>\d+)\)\s*(?P<text>.*)$")


class LegalStructureParser:
    def parse(self, text: str) -> ParsedLegalDocument:
        lines = [line.rstrip() for line in text.splitlines()]
        parent_units: list[ParsedParentUnit] = []
        preamble_lines: list[str] = []
        current_section_title: str | None = None

        index = 0
        while index < len(lines):
            stripped = lines[index].strip()
            if not stripped:
                index += 1
                continue

            section_match = SECTION_RE.match(stripped)
            if section_match:
                current_section_title, index = self._consume_section_title(lines, index, section_match)
                index += 1
                continue

            article_match = ARTICLE_RE.match(stripped)
            if article_match:
                article_number = int(article_match.group("number"))
                body_lines, index = self._collect_article_body(lines, index + 1)
                article_text = self._normalize_block([stripped, *body_lines])
                leaf_units = self._parse_leaf_units(
                    article_number=article_number,
                    article_text=article_text,
                    body_lines=body_lines,
                )
                parent_units.append(
                    ParsedParentUnit(
                        position_key=f"article-{article_number}",
                        section_title=current_section_title,
                        article_number=article_number,
                        text=article_text,
                        leaf_units=leaf_units,
                    )
                )
                continue

            if not parent_units:
                preamble_lines.append(stripped)
            index += 1

        preamble_text = self._normalize_block(preamble_lines)
        if preamble_text:
            parent_units.insert(
                0,
                ParsedParentUnit(
                    position_key="preamble",
                    section_title=None,
                    article_number=None,
                    text=preamble_text,
                    leaf_units=[
                        ParsedLeafUnit(
                            position_key="preamble-leaf",
                            article_number=None,
                            clause_number=None,
                            subclause_number=None,
                            text=preamble_text,
                        )
                    ],
                ),
            )

        return ParsedLegalDocument(parent_units=parent_units)

    def _consume_section_title(
        self,
        lines: list[str],
        index: int,
        match: re.Match[str],
    ) -> tuple[str, int]:
        label = f"{match.group('label')} бөлім"
        inline_title = (match.group("title") or "").strip()
        if inline_title:
            return f"{label}. {inline_title}", index

        probe = index + 1
        while probe < len(lines) and not lines[probe].strip():
            probe += 1

        if probe < len(lines):
            candidate = lines[probe].strip()
            if candidate and not SECTION_RE.match(candidate) and not ARTICLE_RE.match(candidate):
                return f"{label}. {candidate}", probe
        return label, index

    def _collect_article_body(self, lines: list[str], start_index: int) -> tuple[list[str], int]:
        body_lines: list[str] = []
        index = start_index
        while index < len(lines):
            stripped = lines[index].strip()
            if stripped and (SECTION_RE.match(stripped) or ARTICLE_RE.match(stripped)):
                break
            body_lines.append(lines[index])
            index += 1
        return body_lines, index

    def _parse_leaf_units(
        self,
        article_number: int,
        article_text: str,
        body_lines: list[str],
    ) -> list[ParsedLeafUnit]:
        units: list[ParsedLeafUnit] = []
        pending_intro: list[str] = []
        current_lines: list[str] = []
        current_clause_number: int | None = None
        current_subclause_number: int | None = None
        article_intro_count = 0

        def append_article_intro() -> None:
            nonlocal article_intro_count, pending_intro
            intro_text = self._normalize_block(pending_intro)
            if not intro_text:
                pending_intro = []
                return
            article_intro_count += 1
            units.append(
                ParsedLeafUnit(
                    position_key=f"article-{article_number}-intro-{article_intro_count}",
                    article_number=article_number,
                    clause_number=None,
                    subclause_number=None,
                    text=intro_text,
                )
            )
            pending_intro = []

        def append_current() -> None:
            nonlocal current_lines, current_clause_number, current_subclause_number
            text_block = self._normalize_block(current_lines)
            if not text_block:
                current_lines = []
                current_subclause_number = None
                return

            if current_subclause_number is not None:
                position_key = (
                    f"article-{article_number}-clause-{current_clause_number}-"
                    f"subclause-{current_subclause_number}"
                )
            elif current_clause_number is not None:
                position_key = f"article-{article_number}-clause-{current_clause_number}"
            else:
                position_key = f"article-{article_number}-body"

            units.append(
                ParsedLeafUnit(
                    position_key=position_key,
                    article_number=article_number,
                    clause_number=current_clause_number,
                    subclause_number=current_subclause_number,
                    text=text_block,
                )
            )
            current_lines = []
            current_subclause_number = None

        explicit_clause_seen = False
        for raw_line in body_lines:
            stripped = raw_line.strip()
            if not stripped:
                continue

            clause_match = CLAUSE_RE.match(stripped)
            if clause_match:
                append_article_intro()
                append_current()
                current_clause_number = int(clause_match.group("number"))
                current_subclause_number = None
                explicit_clause_seen = True
                clause_text = clause_match.group("text").strip()
                current_lines = [clause_text] if clause_text else []
                continue

            subclause_match = SUBCLAUSE_RE.match(stripped)
            if subclause_match:
                append_article_intro()
                append_current()
                current_subclause_number = int(subclause_match.group("number"))
                subclause_text = subclause_match.group("text").strip()
                current_lines = [subclause_text] if subclause_text else []
                continue

            if current_lines:
                current_lines.append(stripped)
            else:
                pending_intro.append(stripped)

        if not explicit_clause_seen:
            return [
                ParsedLeafUnit(
                    position_key=f"article-{article_number}-fallback",
                    article_number=article_number,
                    clause_number=None,
                    subclause_number=None,
                    text=article_text,
                )
            ]

        append_article_intro()
        append_current()

        if units:
            return units

        return [
            ParsedLeafUnit(
                position_key=f"article-{article_number}-fallback",
                article_number=article_number,
                clause_number=None,
                subclause_number=None,
                text=self._normalize_block(body_lines),
            )
        ]

    @staticmethod
    def _normalize_block(lines: list[str]) -> str:
        normalized_lines: list[str] = []
        blank_pending = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                blank_pending = True
                continue
            if blank_pending and normalized_lines:
                normalized_lines.append("")
            normalized_lines.append(stripped)
            blank_pending = False
        return "\n".join(normalized_lines).strip()
