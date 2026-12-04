import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval import run
from eval.checks import assess


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((run.HERE / "archive-expansion-deepseek.json").read_bytes())
        cls.cases = run.load_cases()

    def test_logged_checks_and_denominators_match_frozen_suite(self):
        rows = self.saved["rows"]
        for case, row in zip(self.cases, rows, strict=True):
            with self.subTest(case=case["id"]):
                self.assertEqual(row["id"], case["id"])
                checks, quotations = assess(case, row["response"])
                self.assertEqual(checks, row["checks"])
                self.assertEqual(quotations, row["quotation_candidates"])

        self.assertEqual(run.summarize(rows), self.saved["summary"]["rag"])

    def test_generate_passes_only_question_and_history_to_chatbot(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "Chatbot") as chatbot:
            path = Path(directory) / "answers.json"
            ask = chatbot.return_value.ask
            ask.side_effect = [row["response"] for row in self.saved["rows"]]

            with redirect_stdout(io.StringIO()):
                self.assertEqual(run.generate(path), 0)

            chatbot.assert_called_once_with(provider="deepseek", model="deepseek-flash")
            for case, call in zip(self.cases, ask.call_args_list, strict=True):
                self.assertEqual(call.args, (case["question"],))
                self.assertEqual(call.kwargs, {"history": case.get("history", [])})

            report = json.loads(path.read_bytes())
            self.assertEqual(report["summary"]["rag"]["checks"], self.saved["summary"]["rag"]["checks"])
            self.assertEqual(report["variants"], ["rag"])
            self.assertEqual(
                report["sha256"][f"eval/{run.CASES.name}"], hashlib.sha256(run.CASES.read_bytes()).hexdigest()
            )

    def test_refuses_existing_outputs_before_making_requests(self):
        with patch.object(run, "Chatbot") as chatbot:
            for path in (run.CASES, run.HERE / "archive-expansion-deepseek.json", run.HERE / "deepeval.json"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unused output"):
                    run.generate(path)
            chatbot.assert_not_called()

    def test_failed_generation_keeps_earlier_answers_and_stops(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(run, "Chatbot") as chatbot:
            path = Path(directory) / "answers.json"
            ask = chatbot.return_value.ask
            ask.side_effect = [self.saved["rows"][0]["response"], RuntimeError("private message")]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(run.generate(path), 1)

            self.assertEqual(ask.call_count, 2)
            report = json.loads(path.read_bytes())
            self.assertEqual(report["rows"][0]["response"], self.saved["rows"][0]["response"])
            self.assertNotIn("private message", report["rows"][1]["error"])
            self.assertEqual(report["summary"]["rag"]["completed"], 1)
            self.assertEqual(report["summary"]["rag"]["errors"], 1)
