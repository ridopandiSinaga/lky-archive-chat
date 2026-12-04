import unittest
from unittest.mock import call, patch

from lky.chat import Chatbot, InvalidEvidence, format_answer


class EvidenceTests(unittest.TestCase):
    def test_cites_only_returned_passages_in_first_use_order(self):
        notes = [{"id": "a"}, {"id": "b"}]
        answer = {"mode": "archive", "paragraphs": [
            {"text": "First point.", "source_ids": ["b", "b"]},
            {"text": "Second point.", "source_ids": ["a", "b"]},
        ]}
        _, text, cited = format_answer(answer, notes, True)
        self.assertEqual(text, "First point. [1]\n\nSecond point. [2] [1]")
        self.assertEqual(cited, [notes[1], notes[0]])

    def test_rejects_unknown_source_unsupported_paragraph_and_verbatim(self):
        for text, ids in [("Claim.", ["fake"]), ("Claim.", []), ('I said "that".', ["a"])]:
            with self.subTest(text=text, ids=ids), self.assertRaises(InvalidEvidence):
                format_answer({"mode": "archive", "paragraphs": [{"text": text, "source_ids": ids}]},
                              [{"id": "a"}], True)

    def test_partial_answer_cites_the_known_fact_and_leaves_the_gap_uncited(self):
        note = {"id": "funding"}
        answer = {"mode": "limit", "paragraphs": [
            {"text": "The memoir describes a plan.", "source_ids": ["funding"]},
            {"text": "The sale price is unknown.", "source_ids": []},
        ]}
        mode, text, cited = format_answer(answer, [note], True)
        self.assertEqual(mode, "limit")
        self.assertEqual(text, "The memoir describes a plan. [1]\n\nThe sale price is unknown.")
        self.assertEqual(cited, [note])

    def test_archive_only_is_explicit(self):
        passage = {"id": "memoir-stikfas", "text": "Stikfas was a brand of stationery gum."}
        with patch("lky.chat.Archive") as archive:
            archive.return_value.search.return_value = [passage]
            result = Chatbot(use_llm=False).ask("What was Stikfas?")

        self.assertEqual(result["engine"], "archive-only")
        self.assertIsNone(result["model"])
        self.assertEqual(result["citations"], [passage])

    def test_archive_only_uses_prior_user_question_for_followups(self):
        history = [
            {"role": "user", "content": "How did the common language help?"},
            {"role": "assistant", "content": "Unsupported reference to Stikfas"},
        ]
        with patch("lky.chat.Archive") as archive:
            search = archive.return_value.search
            search.return_value = []
            bot = Chatbot(use_llm=False)
            bot.ask("Why did that matter?", history)
            bot.ask("What was Stikfas?", history)

        self.assertEqual(search.call_args_list, [
            call("How did the common language help? Why did that matter?", k=5),
            call("What was Stikfas?", k=5),
        ])
