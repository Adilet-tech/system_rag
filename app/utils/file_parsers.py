from pathlib import Path

from pypdf import PdfReader

from app.core.exceptions import DocumentParsingError, UnsupportedFileTypeError
from app.utils.text_cleaning import clean_extracted_text

CONTENT_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
}


def parse_document(path: Path) -> tuple[str, str]:
    extension = path.suffix.lower()
    if extension not in CONTENT_TYPES:
        raise UnsupportedFileTypeError(f"Қолдау көрсетілмейтін файл түрі: {extension}")

    if extension in {".txt", ".md"}:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            raise DocumentParsingError("Файл мәтінін оқу сәтсіз аяқталды.") from exc
    else:
        try:
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise DocumentParsingError("PDF файлын оқу сәтсіз аяқталды.") from exc

    return clean_extracted_text(text), CONTENT_TYPES[extension]
