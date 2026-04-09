from dataclasses import dataclass
import re


ARTICLE_HEADER_RE = re.compile(r"(?m)^(?P<article_number>\d+)-бап\s*$")


@dataclass(slots=True)
class ChunkFragment:
    text: str
    article_number: int | None = None


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_length:
            break
        start = max(end - overlap, 0)

    return chunks


def chunk_document(text: str, chunk_size: int, overlap: int) -> list[ChunkFragment]:
    cleaned = text.strip()
    if not cleaned:
        return []

    article_matches = list(ARTICLE_HEADER_RE.finditer(cleaned))
    if not article_matches:
        return [ChunkFragment(text=chunk) for chunk in chunk_text(cleaned, chunk_size, overlap)]

    fragments: list[ChunkFragment] = []
    preamble = cleaned[: article_matches[0].start()].strip()
    if preamble:
        fragments.extend(
            ChunkFragment(text=chunk, article_number=None)
            for chunk in chunk_text(preamble, chunk_size, overlap)
        )

    for index, match in enumerate(article_matches):
        start = match.start()
        end = article_matches[index + 1].start() if index + 1 < len(article_matches) else len(cleaned)
        article_text = cleaned[start:end].strip()
        article_number = int(match.group("article_number"))
        fragments.extend(
            ChunkFragment(text=chunk, article_number=article_number)
            for chunk in chunk_text(article_text, chunk_size, overlap)
        )

    return fragments
