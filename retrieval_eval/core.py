"""Data contracts and deterministic evidence-based scoring."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class DataError(ValueError):
    """An invalid input file or mismatched record."""


def unique_object(pairs: list[tuple[str, Any]]) -> dict:
    """Reject ambiguous duplicate JSON keys instead of silently overwriting."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise DataError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def reject_constant(raw: str) -> Any:
    raise DataError(f"non-finite JSON constant {raw!r}")


def finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise DataError("JSON number outside finite float range")
    return value


def load_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"),
                          object_pairs_hook=unique_object,
                          parse_constant=reject_constant, parse_float=finite_float)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise DataError(f"{path}: {exc}") from exc


def indexed(records: Any, label: str) -> dict[str, dict]:
    if not isinstance(records, list):
        raise DataError(f"{label} must be an array of objects")
    result = {}
    for record in records:
        if not isinstance(record, dict):
            raise DataError(f"{label} must contain objects")
        key = record.get("id")
        if not isinstance(key, str) or not key.strip() or key in result:
            raise DataError(f"{label}: missing, empty or duplicate id {key!r}")
        result[key] = record
    return result


def string_list(record: dict, field: str) -> list[str]:
    value = record.get(field)
    if (not isinstance(value, list)
            or any(not isinstance(item, str) or not item.strip() for item in value)
            or len(set(value)) != len(value)):
        raise DataError(f"{record['id']}: {field} must be an array of unique nonempty strings")
    return value


def validate_inputs(documents: Any, cases: Any, predictions: Any):
    docs = indexed(documents, "documents")
    gold = indexed(cases, "cases")
    preds = indexed(predictions, "predictions")
    if not docs or not gold:
        raise DataError("documents and cases must not be empty")
    if set(gold) != set(preds):
        missing = sorted(set(gold) - set(preds))
        extra = sorted(set(preds) - set(gold))
        raise DataError(f"prediction IDs differ: missing={missing}, extra={extra}")

    for doc in docs.values():
        if not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise DataError(f"{doc['id']}: document text must be a nonempty string")
    for case in gold.values():
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            raise DataError(f"{case['id']}: question must be nonempty")
        if not isinstance(case.get("answerable"), bool):
            raise DataError(f"{case['id']}: answerable must be boolean")
        expected = string_list(case, "evidence_ids")
        if bool(expected) != case["answerable"] or not set(expected) <= set(docs):
            raise DataError(f"{case['id']}: answerable cases need valid evidence; unanswerable cases need none")
    for pred in preds.values():
        if not isinstance(pred.get("abstain"), bool):
            raise DataError(f"{pred['id']}: abstain must be boolean")
        if not isinstance(pred.get("answer"), str):
            raise DataError(f"{pred['id']}: answer must be a string")
        citations = string_list(pred, "citation_ids")
        string_list(pred, "retrieved_ids")
        if pred["abstain"] and (pred["answer"].strip() or citations):
            raise DataError(f"{pred['id']}: abstention cannot contain answer text or citations")
        if not pred["abstain"] and not pred["answer"].strip():
            raise DataError(f"{pred['id']}: a non-abstaining prediction needs answer text")
    return docs, gold, preds


def ratio(num: float, den: int) -> float | None:
    return round(num / den, 6) if den else None


def ranking_scores(retrieved: list[str], expected: set[str], k: int) -> tuple[float | None, float | None]:
    """Return reciprocal rank and binary nDCG@K, undefined without gold evidence."""
    if not expected:
        return None, None
    ranks = [rank for rank, doc_id in enumerate(retrieved[:k], 1) if doc_id in expected]
    reciprocal_rank = 1 / ranks[0] if ranks else 0.0
    dcg = math.fsum(1 / math.log2(rank + 1) for rank in ranks)
    ideal = math.fsum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(expected)) + 1))
    return reciprocal_rank, dcg / ideal


def evaluate(documents: Any, cases: Any, predictions: Any, k: int = 5) -> dict:
    """Return aggregate and per-case metrics. None means denominator is zero."""
    if type(k) is not int or k < 1:
        raise DataError("k must be a positive integer")
    docs, gold, preds = validate_inputs(documents, cases, predictions)
    counts = dict(cases=0, answerable=0, unanswerable=0, abstained=0,
                  correct_decisions=0, unsupported_answers=0, false_abstentions=0,
                  expected_evidence=0, retrieved_evidence=0, valid_retrieved=0,
                  retrieved=0, answerable_predicted_answered=0,
                  grounded_answerable_answers=0, citations=0,
                  valid_citations=0, relevant_citations=0,
                  cited_expected_evidence=0, cited_in_retrieval=0)
    details = []
    reciprocal_ranks: list[float] = []
    ndcg_scores: list[float] = []
    for cid, case in gold.items():
        pred = preds[cid]
        expected = set(case["evidence_ids"])
        retrieved_list = pred["retrieved_ids"][:k]
        retrieved = set(retrieved_list)
        rr, ndcg = ranking_scores(retrieved_list, expected, k)
        if rr is not None and ndcg is not None:
            reciprocal_ranks.append(rr)
            ndcg_scores.append(ndcg)
        cited = set(pred["citation_ids"])
        valid = cited & docs.keys()
        right = cited & expected
        found = retrieved & expected
        decision_correct = pred["abstain"] != case["answerable"]
        grounded = bool(
            case["answerable"] and not pred["abstain"]
            and expected <= cited and cited <= expected and cited <= retrieved
        )
        issues = []
        if case["answerable"] and pred["abstain"]:
            counts["false_abstentions"] += 1
            issues.append("false_abstention")
        if not case["answerable"] and not pred["abstain"]:
            counts["unsupported_answers"] += 1
            issues.append("answer_on_unanswerable")
        if expected - retrieved:
            issues.append("missing_retrieval_evidence")
        if cited - docs.keys():
            issues.append("unknown_citation")
        if retrieved - docs.keys():
            issues.append("unknown_retrieved_id")
        if cited - retrieved:
            issues.append("citation_not_retrieved_at_k")
        if cited - expected:
            issues.append("irrelevant_citation")
        if case["answerable"] and not pred["abstain"] and expected - cited:
            issues.append("missing_cited_evidence")
        counts["cases"] += 1
        counts["answerable"] += case["answerable"]
        counts["unanswerable"] += not case["answerable"]
        counts["abstained"] += pred["abstain"]
        counts["correct_decisions"] += decision_correct
        counts["expected_evidence"] += len(expected)
        counts["retrieved_evidence"] += len(found)
        counts["valid_retrieved"] += len(retrieved & docs.keys())
        counts["retrieved"] += len(retrieved)
        counts["citations"] += len(cited)
        counts["valid_citations"] += len(valid)
        counts["relevant_citations"] += len(right)
        counts["cited_expected_evidence"] += len(right)
        counts["cited_in_retrieval"] += len(cited & retrieved)
        counts["answerable_predicted_answered"] += case["answerable"] and not pred["abstain"]
        counts["grounded_answerable_answers"] += grounded
        details.append({
            "id": cid, "decision_correct": decision_correct,
            "evidence_recall_at_k": ratio(len(found), len(expected)),
            "reciprocal_rank_at_k": round(rr, 6) if rr is not None else None,
            "ndcg_at_k": round(ndcg, 6) if ndcg is not None else None,
            "citation_precision": ratio(len(right), len(cited)),
            "citation_recall": ratio(len(right), len(expected)),
            "exact_evidence_grounded": grounded if case["answerable"] and not pred["abstain"] else None,
            "missing_evidence": sorted(expected - retrieved),
            "issues": issues,
        })
    c = counts
    metrics = {
        "mean_reciprocal_rank_at_k": ratio(math.fsum(reciprocal_ranks), len(reciprocal_ranks)),
        "mean_ndcg_at_k": ratio(math.fsum(ndcg_scores), len(ndcg_scores)),
        "decision_accuracy": ratio(c["correct_decisions"], c["cases"]),
        "unanswerable_abstention_rate": ratio(c["unanswerable"] - c["unsupported_answers"], c["unanswerable"]),
        "answerable_abstention_rate": ratio(c["false_abstentions"], c["answerable"]),
        "evidence_recall_at_k": ratio(c["retrieved_evidence"], c["expected_evidence"]),
        "retrieved_id_validity_at_k": ratio(c["valid_retrieved"], c["retrieved"]),
        "citation_precision": ratio(c["relevant_citations"], c["citations"]),
        "citation_recall": ratio(c["cited_expected_evidence"], c["expected_evidence"]),
        "citation_id_validity": ratio(c["valid_citations"], c["citations"]),
        "citation_retrieval_consistency_at_k": ratio(c["cited_in_retrieval"], c["citations"]),
        "exact_evidence_grounded_rate_among_answered_answerable": ratio(
            c["grounded_answerable_answers"], c["answerable_predicted_answered"]),
    }
    return {"version": 1, "k": k, "counts": counts, "metrics": metrics, "cases": details}


def compare_predictions(documents: Any, cases: Any, predictions: Any, baseline: Any,
                        k: int = 5) -> dict:
    """Evaluate paired systems against the same labels and cutoff."""
    current = evaluate(documents, cases, predictions, k)
    previous = evaluate(documents, cases, baseline, k)
    deltas = {}
    for name, current_value in current["metrics"].items():
        previous_value = previous["metrics"][name]
        deltas[name] = (round(current_value - previous_value, 6)
                        if current_value is not None and previous_value is not None else None)
    old_cases = {case["id"]: case for case in previous["cases"]}
    new_cases = {case["id"]: case for case in current["cases"]}
    changed_cases = []
    decision_improvements = decision_regressions = 0
    for case_id, new in new_cases.items():
        old = old_cases[case_id]
        improved = new["decision_correct"] and not old["decision_correct"]
        regressed = old["decision_correct"] and not new["decision_correct"]
        decision_improvements += improved
        decision_regressions += regressed
        resolved = sorted(set(old["issues"]) - set(new["issues"]))
        introduced = sorted(set(new["issues"]) - set(old["issues"]))
        if improved or regressed or resolved or introduced:
            changed_cases.append({
                "id": case_id,
                "decision_change": "improved" if improved else "regressed" if regressed else "unchanged",
                "resolved_issues": resolved,
                "introduced_issues": introduced,
            })
    current["baseline_comparison"] = {
        "metrics": previous["metrics"],
        "metric_deltas_current_minus_baseline": deltas,
        "decision_improvements": decision_improvements,
        "decision_regressions": decision_regressions,
        "changed_cases": changed_cases,
    }
    return current
