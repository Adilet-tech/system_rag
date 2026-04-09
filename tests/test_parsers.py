import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.core.exceptions import DocumentParsingError, UnsupportedFileTypeError
from app.services.legal_structure_parser import LegalStructureParser
from app.utils.file_parsers import parse_document


class ParserTests(unittest.TestCase):
    def test_parse_txt_document(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.txt"
            path.write_text("  Бірінші жол.\n\n\nЕкінші жол.  ", encoding="utf-8")

            text, content_type = parse_document(path)

            self.assertEqual(content_type, "text/plain")
            self.assertEqual(text, "Бірінші жол.\n\nЕкінші жол.")

    @patch("app.utils.file_parsers.PdfReader")
    def test_parse_pdf_document(self, pdf_reader_mock):
        page = MagicMock()
        page.extract_text.return_value = "PDF мәтіні"
        pdf_reader_mock.return_value.pages = [page]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.pdf"
            path.write_bytes(b"%PDF-1.4")

            text, content_type = parse_document(path)

            self.assertEqual(content_type, "application/pdf")
            self.assertEqual(text, "PDF мәтіні")

    @patch("app.utils.file_parsers.PdfReader", side_effect=Exception("broken"))
    def test_parse_pdf_document_raises_for_malformed_file(self, _reader_mock):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.pdf"
            path.write_bytes(b"%PDF-1.4")

            with self.assertRaises(DocumentParsingError):
                parse_document(path)

    def test_unsupported_extension_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.docx"
            path.write_bytes(b"test")

            with self.assertRaises(UnsupportedFileTypeError):
                parse_document(path)

    def test_legal_structure_parser_extracts_sections_articles_clauses_and_subclauses(self):
        parser = LegalStructureParser()
        parsed = parser.parse(
            "\n".join(
                [
                    "Қазақстан Республикасының Конституциясы",
                    "",
                    "I бөлім",
                    "Жалпы ережелер",
                    "",
                    "9-бап",
                    "",
                    "1. Қазақстан Республикасының мемлекеттік тілі - қазақ тілі.",
                    "2. Тіл саясаты мына бағыттардан тұрады:",
                    "1) тілді дамыту;",
                    "2) ресми қолдануды қамтамасыз ету.",
                ]
            )
        )

        self.assertEqual(parsed.parent_units[0].position_key, "preamble")
        article_unit = parsed.parent_units[1]
        self.assertEqual(article_unit.section_title, "I бөлім. Жалпы ережелер")
        self.assertEqual(article_unit.article_number, 9)
        self.assertEqual(len(article_unit.leaf_units), 4)
        self.assertEqual(article_unit.leaf_units[0].clause_number, 1)
        self.assertEqual(article_unit.leaf_units[1].clause_number, 2)
        self.assertEqual(article_unit.leaf_units[2].subclause_number, 1)
        self.assertEqual(article_unit.leaf_units[3].subclause_number, 2)

    def test_legal_structure_parser_appends_continuation_lines(self):
        parser = LegalStructureParser()
        parsed = parser.parse(
            "15-бап\n\n1. Адам құқықтары танылады.\nБұл кепілдік барлық адамға беріледі."
        )

        leaf_unit = parsed.parent_units[0].leaf_units[0]
        self.assertIn("Бұл кепілдік барлық адамға беріледі.", leaf_unit.text)

    def test_legal_structure_parser_uses_full_article_as_fallback_leaf(self):
        parser = LegalStructureParser()
        parsed = parser.parse("10-бап\nҚазақстан Республикасы халықаралық құқық қағидаттарын құрметтейді.")

        article_unit = parsed.parent_units[0]
        self.assertEqual(len(article_unit.leaf_units), 1)
        self.assertEqual(article_unit.leaf_units[0].position_key, "article-10-fallback")
        self.assertIn("10-бап", article_unit.leaf_units[0].text)
