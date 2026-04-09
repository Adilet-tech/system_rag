import tempfile
import unittest
from pathlib import Path

from app.core.config import Settings


class ConfigTests(unittest.TestCase):
    def test_settings_load_from_env_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as handle:
            handle.write("QDRANT_URL=http://example.com:6333\n")
            handle.write("QDRANT_LEAF_COLLECTION=legal_leaf\n")
            handle.write("QDRANT_PARENT_COLLECTION=legal_parent\n")
            handle.write("REGISTRY_DB_PATH=data/test_registry.sqlite3\n")
            handle.write("ALLOW_NON_KAZAKH_INPUT=false\n")
            handle.write("TOP_K=7\n")
            env_path = Path(handle.name)

        try:
            settings = Settings(_env_file=env_path)
            self.assertEqual(settings.qdrant_url, "http://example.com:6333")
            self.assertEqual(settings.qdrant_leaf_collection, "legal_leaf")
            self.assertEqual(settings.qdrant_parent_collection, "legal_parent")
            self.assertEqual(settings.registry_db_path, Path("data/test_registry.sqlite3"))
            self.assertFalse(settings.allow_non_kazakh_input)
            self.assertEqual(settings.top_k, 7)
        finally:
            env_path.unlink(missing_ok=True)
