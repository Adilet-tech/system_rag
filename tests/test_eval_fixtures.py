import json
import unittest
from pathlib import Path


class EvalFixtureTests(unittest.TestCase):
    def test_legal_qa_fixture_groups_exist(self):
        fixture_path = Path("tests/fixtures/legal_qa_samples.json")
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))

        self.assertIn("factual", payload)
        self.assertIn("structural", payload)
        self.assertIn("compare", payload)
        self.assertIn("multi_hop", payload)
        self.assertTrue(payload["structural"])
