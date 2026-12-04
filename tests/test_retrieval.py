import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from lky.retrieval import Archive


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "fixture.json"
        docs = [
            ("gum", "Industrial opportunity", "Stikfas was a brand of stationery paste."),
            ("english", "Common language", "A shared working language helped different communities."),
        ]
        self.path.write_text(json.dumps([
            {"id": key, "title": title, "date": "2000", "kind": "speech",
             "url": f"https://example.org/{key}",
             "passages": [{"id": key + "-1", "locator": "Paragraph 1", "text": text}]}
            for key, title, text in docs
        ]))

        self.encoder = Mock()
        self.encoder.passage_embed.return_value = [[4, 0], [0, 2]]
        with patch("lky.retrieval._embedding_model", return_value=self.encoder):
            self.archive = Archive(self.path)

    def test_returns_relevant_passages_with_their_source_details(self):
        self.encoder.query_embed.return_value = [[1, 0]]
        found = self.archive.search("What stationery did Lee sell?")
        self.assertEqual([row["id"] for row in found], ["gum-1"])
        self.assertEqual(found[0]["locator"], "Paragraph 1")
        self.assertEqual(found[0]["url"], "https://example.org/gum")
        found[0]["text"] = "Mutated copy"
        self.assertIn("stationery", self.archive.search("Stikfas")[0]["text"])

    def test_ranks_by_cosine_and_drops_weak_matches(self):
        self.encoder.query_embed.return_value = [[3, 4]]
        result = self.archive.search("Compare both topics", k=1)
        self.assertEqual([row["id"] for row in result], ["english-1"])

        self.encoder.query_embed.return_value = [[1, 1]]
        result = self.archive.search("Equally close topics")
        self.assertEqual([row["id"] for row in result], ["gum-1", "english-1"])

        self.encoder.query_embed.return_value = [[4, 10]]
        result = self.archive.search("Similar language passage")
        self.assertEqual([row["id"] for row in result], ["english-1"])

        self.encoder.query_embed.return_value = [[-1, -1]]
        self.assertEqual(self.archive.search("Unrelated topic"), [])

    def test_skips_inputs_without_searchable_words(self):
        for question in ("", "Who was he?"):
            with self.subTest(question=question):
                self.assertEqual(self.archive.search(question), [])
        self.encoder.query_embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
