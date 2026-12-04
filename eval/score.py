"""Score the frozen RAG answers with DeepEval's four native LLM metrics."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import gettempdir

# Configure DeepEval before import to disable telemetry and tracing. Judging uses the DeepSeek API.
os.environ.update({
    "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
    "CONFIDENT_TRACING_ENABLED": "NO",
    "DEEPEVAL_UPDATE_WARNING_OPT_IN": "0",
    "DEEPEVAL_DISABLE_DOTENV": "1",
})
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
import portalocker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from lky.models import model_settings

CASES = HERE / "archive-expansion-cases.json"
ANSWERS = HERE / "archive-expansion-deepseek.json"
ARCHIVE = ROOT / "data/archive.json"
THRESHOLD = 0.70
ANSWER_METRICS = {"faithfulness": FaithfulnessMetric, "answer_relevancy": AnswerRelevancyMetric}
CONTEXT_METRICS = {"contextual_precision": ContextualPrecisionMetric, "contextual_recall": ContextualRecallMetric}
METRICS = {**ANSWER_METRICS, **CONTEXT_METRICS}


class DeepSeekJudge(DeepEvalBaseLLM):
    """Answer DeepEval's prompts using the structured schema supplied by each metric."""

    def __init__(self, settings):
        self.settings = settings
        super().__init__(model=settings.model)

    def load_model(self):
        return self.settings.make_client(timeout=90, max_retries=2)

    def get_model_name(self):
        return self.settings.model

    def generate(self, prompt, schema=None):
        request = {
            "model": self.settings.model,
            "input": prompt,
            "reasoning": {"effort": self.settings.reasoning_effort},
            "store": False,
        }
        if schema is None:
            return self.model.responses.create(**request).output_text

        result = self.model.responses.parse(**request, text_format=schema).output_parsed
        if result is None:
            raise ValueError("The judge did not return the required metric fields.")
        return result

    async def a_generate(self, prompt, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema=schema)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def load_cases(answers_path):
    """Match each saved answer and its ordered retrieval context to the frozen inputs."""
    saved = json.loads(answers_path.read_bytes())
    for path in (CASES, ARCHIVE):
        if saved["sha256"].get(path.relative_to(ROOT).as_posix()) != fingerprint(path):
            raise ValueError(f"{path.name} differs from the generation input.")
    if saved["generation"] != "live" or saved["variants"] != ["rag"] or saved["retrieval"] != "dense":
        raise ValueError("Expected live RAG answers from the dense retriever.")

    labels = [entry["vars"] for entry in json.loads(CASES.read_bytes())]
    rows = {row["id"]: row for row in saved["rows"]}
    ids = [label["id"] for label in labels]
    if not ids or len(rows) != len(saved["rows"]) or len(set(ids)) != len(ids) or set(rows) != set(ids):
        raise ValueError("Expected one saved answer for every unique case ID.")
    notes = {
        passage["id"]: {"id": passage["id"], "title": doc["title"], "date": doc["date"], "text": passage["text"]}
        for doc in json.loads(ARCHIVE.read_bytes()) for passage in doc["passages"]
    }

    cases = {}
    for label in labels:
        case_id = label["id"]
        row = rows[case_id]
        history = label.get("history", [])
        answer = row.get("response", {})
        if (
            row["variant"] != "rag" or row.get("error") or not answer.get("rag")
            or answer.get("engine") != "deepseek" or answer.get("retrieval_mode") != "dense"
            or answer.get("validation_failed") or not answer["answer"].strip()
        ):
            raise ValueError(f"{case_id} has no usable DeepSeek RAG answer.")
        if (
            row["question"] != label["question"] or row["history"] != history
            or row["expected_mode"] != label["mode"] or row["reference"] != label["reference"]
            or row["gold_ids"] != label["gold_ids"]
        ):
            raise ValueError(f"{case_id} differs from its frozen question or reference.")

        question = label["question"]
        if history:
            dialogue = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history)
            question = f"Earlier conversation:\n{dialogue}\n\nCurrent user question:\n{question}"
        context = []
        for passage in answer["retrieved"]:
            note = notes[passage["id"]]
            if any(passage[field] != value for field, value in note.items()):
                raise ValueError(f"{case_id} contains a passage that differs from the archive.")
            context.append(json.dumps(note, ensure_ascii=False))

        case = LLMTestCase(input=question, actual_output=answer["answer"], retrieval_context=context)
        # The two limit cases have no source-backed reference to retrieve.
        reference = label["reference"] if label["gold_ids"] else None
        cases[case_id] = (case, reference)
    return cases


def score_metric(name, judge, case, reference):
    if name in CONTEXT_METRICS:
        case = case.model_copy(update={"expected_output": reference})
    metric = METRICS[name](
        model=judge, threshold=THRESHOLD, include_reason=True, async_mode=False, eval_mode="llm",
    )
    metric.measure(case, _show_indicator=False)
    if not 0 <= metric.score <= 1 or not metric.reason or not metric.reason.strip():
        raise ValueError("DeepEval did not return a valid score and reason.")
    verdicts = [v.model_dump(mode="json") for v in metric.verdicts if v is not None]
    if name == "contextual_precision" and len(verdicts) != len(case.retrieval_context):
        raise ValueError("Contextual precision needs one verdict per retrieved passage.")
    return {"status": "graded", "score": metric.score, "reason": metric.reason, "verdicts": verdicts}


def summarize(rows):
    summary = {}
    for name in METRICS:
        results = [metrics.get(name, {}) for metrics in rows.values()]
        scores = [result["score"] for result in results if result.get("status") == "graded"]
        skipped = sum(result.get("status") == "not_applicable" for result in results)
        summary[name] = {
            "eligible": len(rows) - skipped,
            "graded": len(scores),
            "not_applicable": skipped,
            "pending": sum(not result for result in results),
            "errors": sum(result.get("status") == "error" for result in results),
            "mean": mean(scores) if scores else None,
            "passed": sum(score >= THRESHOLD for score in scores),
        }
    return summary


def load_checkpoint(path, config, cases):
    """A completed earlier run can be read; only its original grader can resume it."""
    previous = json.loads(path.read_bytes())
    saved_config = previous.get("configuration", {}).copy()
    saved_runner = saved_config.pop("runner_sha256", "")
    current_config = config.copy()
    current_runner = current_config.pop("runner_sha256")
    rows = previous["rows"]
    if (
        not isinstance(saved_runner, str) or not re.fullmatch(r"[0-9a-f]{64}", saved_runner)
        or saved_config != current_config or set(rows) != set(cases)
    ):
        raise ValueError("The existing output belongs to another run. Select a new --output.")

    for case_id, metrics in rows.items():
        case, reference = cases[case_id]
        if not isinstance(metrics, dict) or metrics.keys() - METRICS.keys():
            raise ValueError(f"Unexpected metrics in checkpoint for {case_id}.")
        for name, result in metrics.items():
            if not isinstance(result, dict):
                raise ValueError(f"Invalid checkpoint result: {case_id} {name}.")
            if name in CONTEXT_METRICS and reference is None:
                if result != {"status": "not_applicable", "reason": "No source-backed reference."}:
                    raise ValueError(f"Unexpected context score for {case_id}.")
                continue
            if result.get("status") == "error":
                continue
            score = result.get("score")
            reason = result.get("reason")
            verdicts = result.get("verdicts")
            if (
                result.get("status") != "graded" or type(score) not in (float, int) or not 0 <= score <= 1
                or not isinstance(reason, str) or not reason.strip() or not isinstance(verdicts, list)
                or any(not isinstance(verdict, dict) for verdict in verdicts)
                or (name == "contextual_precision" and len(verdicts) != len(case.retrieval_context))
            ):
                raise ValueError(f"Invalid checkpoint score for {case_id} {name}.")

    summary = summarize(rows)
    if previous.get("summary") != summary:
        raise ValueError("Checkpoint summary differs from its per-case scores.")
    if saved_runner != current_runner and any(metric["pending"] or metric["errors"] for metric in summary.values()):
        raise ValueError("A partial report from a different grader cannot be resumed. Select a new --output.")
    return rows


def report_lock(output):
    # Use the same OS lock for different spellings of one destination on Windows.
    destination = os.path.normcase(str(output.resolve()))
    key = sha256(os.fsencode(destination)).hexdigest()
    path = Path(gettempdir()) / f"lky-deepeval-{key}.lock"
    return portalocker.Lock(path, mode="a", timeout=0, fail_when_locked=True)


def evaluate(args):
    if args.dry_run:
        return evaluate_report(args)
    try:
        with report_lock(args.output):
            return evaluate_report(args)
    except portalocker.exceptions.AlreadyLocked as exc:
        raise ValueError("Another scoring process is using this output.") from exc


def evaluate_report(args):
    if args.output.resolve() in {path.resolve() for path in (args.input, CASES, ARCHIVE)}:
        raise ValueError("Choose an output separate from the cases, archive, and saved answers.")
    cases = load_cases(args.input)
    load_dotenv(ROOT / ".env")
    settings = model_settings(provider="deepseek", judge=True)
    config = {
        "cases_sha256": fingerprint(CASES),
        "archive_sha256": fingerprint(ARCHIVE),
        "answers_sha256": fingerprint(args.input),
        "runner_sha256": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "deepeval_version": version("deepeval"),
        "openai_version": version("openai"),
        "judge_provider": settings.provider,
        "judge_model": settings.model,
        "reasoning_effort": settings.reasoning_effort,
        "threshold": THRESHOLD,
    }
    if config["deepeval_version"] != "4.3.7":
        raise ValueError("Install the version pinned in requirements-eval.txt.")
    rows = {case_id: {} for case_id in cases}
    if args.output.exists():
        rows = load_checkpoint(args.output, config, cases)

    pending = []
    for case_id, (case, reference) in cases.items():
        for name in METRICS:
            if name in CONTEXT_METRICS and reference is None:
                rows[case_id][name] = {"status": "not_applicable", "reason": "No source-backed reference."}
            elif rows[case_id].get(name, {}).get("status") != "graded":
                pending.append((case_id, name))

    print(f"{len(cases)} saved answers; {len(pending)} pending metric scores.", flush=True)
    if args.dry_run or not pending:
        print(json.dumps(summarize(rows), indent=2))
        return 0

    judge = DeepSeekJudge(settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(score_metric, name, judge, *cases[case_id]): (case_id, name)
            for case_id, name in pending
        }
        for future in as_completed(jobs):
            case_id, name = jobs[future]
            fatal = False
            try:
                result = future.result()
            except Exception as exc:
                # Provider messages may contain credentials or request data.
                status = getattr(exc, "status_code", None)
                result = {"status": "error", "error_type": type(exc).__name__, "http_status": status}
                fatal = status in (401, 402, 403, 404)
            rows[case_id][name] = result
            report = {"configuration": config, "summary": summarize(rows), "rows": rows}
            tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(args.output)
            print(case_id, name, result.get("score", result["status"]), flush=True)
            if fatal:
                for remaining in jobs:
                    remaining.cancel()
                print(f"Judge HTTP {status}; completed scores are saved.", file=sys.stderr)
                return 1
    return int(any(metric["errors"] for metric in report["summary"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ANSWERS, help="Saved dense RAG answers.")
    parser.add_argument("--output", type=Path, default=HERE / "deepeval.json")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without judging or writing.")
    return evaluate(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
