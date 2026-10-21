from __future__ import annotations

from dataclasses import dataclass

from vortex.materialize import MaterializedSeed
from vortex.metrics import finite_vector, ranking_key


@dataclass(frozen=True)
class SeedValidity:
    valid: bool
    reason: str
    ordered_ids: list[int]
    ranking_keys: list[float]


def validate_materialized_seed(seed: MaterializedSeed, *, tie_epsilon: float = 1e-9) -> SeedValidity:
    candidates = _visible_candidates(seed)
    if len(candidates) < seed.top_k + 1:
        return SeedValidity(False, "insufficient_candidates", [], [])
    if seed.metric in {"l1", "l2", "ip", "cosine"}:
        if not finite_vector(seed.query_vector):
            return SeedValidity(False, "non_finite_vector", [], [])
        if any(not finite_vector(vector) for _, vector in candidates):
            return SeedValidity(False, "non_finite_vector", [], [])

    scored = []
    try:
        for candidate_id, vector in candidates:
            scored.append((ranking_key(seed.metric, seed.query_vector, vector), int(candidate_id)))
    except ValueError:
        return SeedValidity(False, "invalid_metric_domain", [], [])

    scored.sort(key=lambda item: (-item[0], item[1]))
    ordered_ids = [candidate_id for _, candidate_id in scored]
    keys = [key for key, _ in scored]
    for left, right in zip(keys[: seed.top_k - 1], keys[1 : seed.top_k]):
        if abs(left - right) <= tie_epsilon:
            return SeedValidity(False, "top_k_tie", ordered_ids, keys)
    if abs(keys[seed.top_k - 1] - keys[seed.top_k]) <= tie_epsilon:
        return SeedValidity(False, "top_k_boundary_tie", ordered_ids, keys)
    return SeedValidity(True, "valid", ordered_ids, keys)


def _visible_candidates(seed: MaterializedSeed) -> list[tuple[int, list[float]]]:
    filter_config = seed.query_config.get("filter")
    if not isinstance(filter_config, dict):
        return list(zip(seed.candidate_ids, seed.candidate_vectors))
    if filter_config.get("field") != "category" or filter_config.get("op") != "eq":
        return list(zip(seed.candidate_ids, seed.candidate_vectors))
    expected = str(filter_config["value"])
    visible = []
    for index, (candidate_id, vector) in enumerate(zip(seed.candidate_ids, seed.candidate_vectors)):
        payload = seed.candidate_payloads[index] if index < len(seed.candidate_payloads) else {}
        if str(payload.get("category")) == expected:
            visible.append((candidate_id, vector))
    return visible
