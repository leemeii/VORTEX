from __future__ import annotations

import math
from dataclasses import dataclass

from vortex.qdrant_adapter import QdrantSearchResult


@dataclass(frozen=True)
class NormalizedResult:
    target: str
    metric: str
    ordered_ids: tuple[int, ...]
    ranking_scores: tuple[float, ...]
    comparable: bool
    reason: str


@dataclass(frozen=True)
class OracleDecision:
    passed: bool
    comparable: bool
    reason: str
    original: NormalizedResult
    mutant: NormalizedResult


def normalize_result(target: str, metric: str, result: QdrantSearchResult, expected_k: int) -> NormalizedResult:
    ordered_ids = tuple(int(value) for value in result.ordered_ids)
    if len(ordered_ids) != expected_k:
        return NormalizedResult(target, metric, ordered_ids, tuple(), False, "wrong_result_count")
    if len(set(ordered_ids)) != len(ordered_ids):
        return NormalizedResult(target, metric, ordered_ids, tuple(), False, "duplicate_identifiers")
    scores = tuple(_normalize_score(target, metric, score) for score in result.scores)
    if result.scores and len(result.scores) != expected_k:
        return NormalizedResult(target, metric, ordered_ids, scores, False, "wrong_score_count")
    if any(not math.isfinite(score) for score in scores):
        return NormalizedResult(target, metric, ordered_ids, scores, False, "non_finite_score")
    return NormalizedResult(target, metric, ordered_ids, scores, True, "comparable")


def decide_metamorphic_relation(
    target: str,
    metric: str,
    original: QdrantSearchResult,
    mutant: QdrantSearchResult,
    expected_k: int,
) -> OracleDecision:
    normalized_original = normalize_result(target, metric, original, expected_k)
    normalized_mutant = normalize_result(target, metric, mutant, expected_k)
    comparable = normalized_original.comparable and normalized_mutant.comparable
    if not comparable:
        return OracleDecision(
            passed=False,
            comparable=False,
            reason=f"{normalized_original.reason}/{normalized_mutant.reason}",
            original=normalized_original,
            mutant=normalized_mutant,
        )
    if normalized_original.ordered_ids == normalized_mutant.ordered_ids:
        return OracleDecision(True, True, "ordered_ids_equal", normalized_original, normalized_mutant)
    return OracleDecision(False, True, "ordered_ids_differ", normalized_original, normalized_mutant)


def _normalize_score(target: str, metric: str, score: float) -> float:
    value = float(score)
    if target == "faiss" and metric == "l2":
        return -math.sqrt(max(value, 0.0))
    if target == "weaviate" and metric in {"cosine", "ip"}:
        return -value
    if target == "milvus" and metric == "jaccard":
        return -value
    if metric in {"l1", "l2", "hamming"}:
        return -value
    return value


def score_order_is_monotone(result: NormalizedResult, epsilon: float = 1e-9) -> bool:
    if not result.ranking_scores:
        return True
    return all(
        left + epsilon >= right
        for left, right in zip(result.ranking_scores, result.ranking_scores[1:])
    )


def explain_decision(decision: OracleDecision) -> dict[str, object]:
    return {
        "passed": decision.passed,
        "comparable": decision.comparable,
        "reason": decision.reason,
        "original": {
            "target": decision.original.target,
            "metric": decision.original.metric,
            "ordered_ids": list(decision.original.ordered_ids),
            "ranking_scores": list(decision.original.ranking_scores),
            "comparable": decision.original.comparable,
            "reason": decision.original.reason,
            "score_order_monotone": score_order_is_monotone(decision.original),
        },
        "mutant": {
            "target": decision.mutant.target,
            "metric": decision.mutant.metric,
            "ordered_ids": list(decision.mutant.ordered_ids),
            "ranking_scores": list(decision.mutant.ranking_scores),
            "comparable": decision.mutant.comparable,
            "reason": decision.mutant.reason,
            "score_order_monotone": score_order_is_monotone(decision.mutant),
        },
    }
