"""Generate a fresh set of answers for the 20 published evaluation cases."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

from eval.checks import assess
from lky.chat import Chatbot, TOKEN_FIELDS

CASES = HERE / "archive-expansion-cases.json"
CORPUS = ROOT / "data/archive.json"


def load_cases():
    cases = [entry["vars"] for entry in json.loads(CASES.read_bytes())]
    archive = json.loads(CORPUS.read_bytes())
    passage_ids = {p["id"] for document in archive for p in document["passages"]}

    if len(cases) != 20 or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected the 20 evaluation cases with unique IDs.")
    for case in cases:
        gold = case["gold_ids"]
        if not case["question"].strip() or not case["reference"].strip():
            raise ValueError(f"Missing question or reference in {case['id']}.")
        if not isinstance(gold, list) or not set(gold) <= passage_ids:
            raise ValueError(f"Invalid reference passage IDs in {case['id']}.")
        if case["mode"] not in {"archive", "limit"} or bool(gold) != (case["mode"] == "archive"):
            raise ValueError(f"Reference passages and expected response mode disagree in {case['id']}.")
    return cases


def answer_case(bot, case):
    history = case.get("history", [])
    row = {
        "id": case["id"],
        "kind": case["kind"],
        "variant": "rag",
        "question": case["question"],
        "history": history,
        "expected_mode": case["mode"],
        "reference": case["reference"],
        "gold_ids": case["gold_ids"],
    }

    started = perf_counter()
    try:
        response = bot.ask(case["question"], history=history)
        if response["engine"] != "deepseek" or response.get("validation_failed"):
            raise ValueError("The model did not return a validated answer.")
        checks, quotations = assess(case, response)
        row.update(response=response, checks=checks, quotation_candidates=quotations)
    except Exception as exc:
        # Provider error messages can include credentials or private endpoint information.
        row["error"] = f"{type(exc).__name__}: generation or scoring did not complete."

    row["latency_ms"] = round((perf_counter() - started) * 1000, 1)
    return row


def summarize(rows):
    completed = [row for row in rows if "response" in row]
    check_names = sorted({name for row in completed for name in row["checks"]})
    counts = {}
    for name in check_names:
        outcomes = [row["checks"][name] for row in completed if name in row["checks"]]
        counts[name] = {"pass": sum(outcomes), "n": len(outcomes)}

    by_mode = {}
    for mode in ("archive", "interpretation", "limit"):
        matches = [row["checks"]["mode_match"] for row in completed if row["expected_mode"] == mode]
        by_mode[mode] = {"correct": sum(matches), "n": len(matches)}

    times = sorted(row["latency_ms"] for row in completed)
    latency = None
    if times:
        latency = {
            "median_ms": round(statistics.median(times), 2),
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        }

    return {
        "completed": len(completed),
        "attempted": len(rows),
        "errors": len(rows) - len(completed),
        "checks": counts,
        "by_expected_mode": by_mode,
        "models": sorted({row["response"]["model"] for row in completed}),
        "engines": sorted({row["response"]["engine"] for row in completed}),
        "tokens": {
            field: sum(row["response"]["usage"][field] for row in completed)
            for field in TOKEN_FIELDS
        },
        "quotes_for_review": sum(len(row["quotation_candidates"]) for row in completed),
        "latency": latency,
    }


def save_progress(output, report):
    """Replace the last valid trace only after the next one has been written."""
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def generate(output):
    """Write a new trace, preserving completed answers if a later model call fails."""
    output = output.resolve()
    if output.exists() or output == HERE / "deepeval.json":
        raise ValueError("Choose an unused output filename for the new generation trace.")

    cases = load_cases()
    files = (
        CORPUS, CASES, HERE / "checks.py", HERE / "run.py",
        ROOT / "lky/chat.py", ROOT / "lky/models.py",
        ROOT / "lky/query_plan.py", ROOT / "lky/retrieval.py",
    )
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        "split": CASES.stem,
        "retrieval": "dense",
        "variants": ["rag"],
        "generation": "live",
        "rows": [],
        "summary": {},
    }
    bot = Chatbot(provider="deepseek", model="deepseek-flash")

    # Reserve the filename before making paid requests. A second process must choose its own file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream)

    for case in cases:
        row = answer_case(bot, case)
        report["rows"].append(row)
        if "error" in row or len(report["rows"]) == len(cases):
            report["summary"]["rag"] = summarize(report["rows"])

        save_progress(output, report)
        print(case["id"], row.get("error", "recorded"), flush=True)
        if "error" in row:
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "my-answers.json")
    args = parser.parse_args()
    try:
        return generate(args.output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
