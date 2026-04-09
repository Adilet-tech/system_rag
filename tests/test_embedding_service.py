import unittest
from unittest.mock import Mock, patch

from requests import HTTPError

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.services.embedding_service import EmbeddingService


class EmbeddingServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = EmbeddingService(Settings(_env_file=None))

    @patch("app.services.embedding_service.requests.post")
    def test_embed_texts_uses_embed_endpoint_for_single_item_requests(self, post_mock):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"embeddings": [[0.1, 0.2]]}
        post_mock.return_value = response

        result = self.service.embed_texts(["a"])

        self.assertEqual(result, [[0.1, 0.2]])
        self.assertIn("/api/embed", post_mock.call_args.args[0])

    @patch("app.services.embedding_service.requests.post")
    def test_embed_texts_processes_inputs_serially(self, post_mock):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.side_effect = [
            {"embeddings": [[0.1]]},
            {"embeddings": [[0.2]]},
            {"embeddings": [[0.3]]},
        ]
        post_mock.return_value = response

        result = self.service.embed_texts(["a", "b", "c"])

        self.assertEqual(result, [[0.1], [0.2], [0.3]])
        self.assertEqual(post_mock.call_count, 3)

    @patch("app.services.embedding_service.requests.post")
    def test_embed_texts_falls_back_to_legacy_single_requests(self, post_mock):
        batch_response = Mock()
        batch_response.raise_for_status.side_effect = HTTPError("404")
        legacy_response_one = Mock()
        legacy_response_one.raise_for_status.return_value = None
        legacy_response_one.json.return_value = {"embedding": [0.1, 0.2]}
        legacy_response_two = Mock()
        legacy_response_two.raise_for_status.return_value = None
        legacy_response_two.json.return_value = {"embedding": [0.3, 0.4]}
        post_mock.side_effect = [batch_response, legacy_response_one, legacy_response_two]

        result = self.service.embed_texts(["a", "b"])

        self.assertEqual(result, [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(post_mock.call_count, 3)

    @patch("app.services.embedding_service.requests.get")
    def test_is_ready_checks_embedding_model_presence(self, get_mock):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "models": [{"name": "llama3.1:latest"}, {"name": "nomic-embed-text:latest"}]
        }
        get_mock.return_value = response

        self.assertTrue(self.service.is_ready())

    @patch("app.services.embedding_service.requests.post")
    def test_embed_text_raises_actionable_error_when_all_endpoints_fail(self, post_mock):
        failed_response = Mock()
        failed_response.status_code = 500
        failed_response.text = "internal embedding error"
        failed_response.raise_for_status.side_effect = HTTPError("broken", response=failed_response)
        post_mock.return_value = failed_response

        with self.assertRaises(ExternalServiceError) as exc:
            self.service.embed_text("a")

        self.assertIn("Ollama", exc.exception.detail)
        self.assertIn("HTTP 500", exc.exception.detail)

    def test_prepare_text_truncates_oversized_input(self):
        oversized = "a" * 7000 + "b" * 7000

        prepared = self.service._prepare_text(oversized)

        self.assertLessEqual(len(prepared), 1205)
        self.assertIn("...", prepared)
