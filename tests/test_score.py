from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("deepeval"), "Requires the optional evaluation environment")
class DeepEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from eval import score
        cls.scorer = score

    def test_metric_inputs_keep_the_reference_out_of_answer_grading(self):
        scorer = self.scorer
        cases = scorer.load_cases(scorer.ANSWERS)
        self.assertEqual(len(cases), 20)
        self.assertEqual(sum(ref is not None for _, ref in cases.values()), 18)
        case, reference = next((case, ref) for case, ref in cases.values() if ref)

        for name in scorer.METRICS:
            with self.subTest(metric=name):
                metric = Mock(score=1.0, reason="Supported.", verdicts=[])
                if name == "contextual_precision":
                    metric.verdicts = [Mock() for _ in case.retrieval_context]
                with patch.dict(scorer.METRICS, {name: Mock(return_value=metric)}):
                    scorer.score_metric(name, None, case, reference)
                observed = metric.measure.call_args.args[0]
                self.assertEqual(observed.expected_output, reference if name in scorer.CONTEXT_METRICS else None)
                self.assertEqual(observed.retrieval_context, case.retrieval_context)
        self.assertIsNone(case.expected_output)

    def test_resume_only_retries_missing_or_failed_scores(self):
        scorer = self.scorer
        graded = {"status": "graded", "score": 0.0, "reason": "Unsupported.", "verdicts": []}
        attempts = 0

        def grade(name, judge, case, reference):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ValueError("simulated interruption")
            if name == "contextual_precision":
                return {**graded, "verdicts": [{"verdict": "no"} for _ in case.retrieval_context]}
            return graded

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            args = SimpleNamespace(input=scorer.ANSWERS, output=Path(directory) / "scores.json", workers=1,
                                   dry_run=False)
            with patch.object(scorer, "DeepSeekJudge"), patch.object(scorer, "score_metric", side_effect=grade):
                self.assertEqual(scorer.evaluate(args), 1)
            with patch.object(scorer, "DeepSeekJudge"), patch.object(scorer, "score_metric", return_value=graded) as retry:
                self.assertEqual(scorer.evaluate(args), 0)
                retry.assert_called_once()

            report = json.loads(args.output.read_bytes())
            self.assertEqual(report["summary"]["faithfulness"]["graded"], 20)
            self.assertEqual(report["summary"]["faithfulness"]["passed"], 0)
            self.assertEqual(report["summary"]["contextual_recall"]["eligible"], 18)
            self.assertEqual(report["summary"]["contextual_recall"]["not_applicable"], 2)
            report["configuration"]["answers_sha256"] = "different input"
            args.output.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "another run"):
                scorer.evaluate(args)

    def test_same_output_lock_fails_before_judging(self):
        scorer = self.scorer
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.json"
            args = SimpleNamespace(output=path, dry_run=False)
            with scorer.report_lock(path), patch.object(scorer, "evaluate_report") as run:
                with self.assertRaisesRegex(ValueError, "Another scoring process"):
                    scorer.evaluate(args)
                run.assert_not_called()
            self.assertFalse(path.exists())

    def test_earlier_grader_report_must_be_complete_and_valid_to_read(self):
        scorer = self.scorer
        original = json.loads((scorer.HERE / "deepeval.json").read_bytes())
        original["configuration"]["runner_sha256"] = "a" * 64
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), patch.object(scorer, "DeepSeekJudge") as judge:
            args = SimpleNamespace(input=scorer.ANSWERS, output=Path(directory) / "scores.json",
                                   workers=1, dry_run=False)
            raw = json.dumps(original).encode()
            args.output.write_bytes(raw)
            self.assertEqual(scorer.evaluate(args), 0)
            self.assertEqual(args.output.read_bytes(), raw)

            case_id = next(iter(original["rows"]))
            del original["rows"][case_id]["faithfulness"]
            original["summary"] = scorer.summarize(original["rows"])
            args.output.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot be resumed"):
                scorer.evaluate(args)

            original["rows"][case_id]["faithfulness"] = {
                "status": "graded", "score": float("nan"), "reason": "Invalid", "verdicts": []
            }
            args.output.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint score"):
                scorer.evaluate(args)
            judge.assert_not_called()
