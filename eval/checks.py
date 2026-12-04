"""Deterministic checks on the chatbot's saved answer and retrieved passage IDs."""

import re


def assess(case, response):
    """Count gold-passage checks only for questions with a source-backed answer."""
    gold = set(case["gold_ids"])
    retrieved = [item["id"] for item in response["retrieved"]]
    citations = [item["id"] for item in response["citations"]]

    checks = {
        "mode_match": response["mode"] == case["mode"],
        "citations_from_context": all(source_id in retrieved for source_id in citations),
    }
    if gold:
        checks["cites_gold_passage"] = bool(gold.intersection(citations))
        checks["hit_at_5"] = bool(gold.intersection(retrieved[:5]))

    quotation_candidates = re.findall(r'[“"]([^“”"\n]{2,400})[”"]', response["answer"])
    return checks, quotation_candidates
