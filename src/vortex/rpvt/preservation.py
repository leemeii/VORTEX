from __future__ import annotations

from dataclasses import dataclass

from vortex.materialize import MaterializedSeed
from vortex.metrics import ranking_key
from vortex.rpvt import apply_rpvt_instance, rpvt_variants


@dataclass(frozen=True)
class PreservationCheck:
    construction: str
    preserved: bool
    original_ordered_ids: tuple[int, ...]
    mutant_ordered_ids: tuple[int, ...]
    original_keys: tuple[float, ...]
    mutant_keys: tuple[float, ...]
    reason: str


def check_preservation(seed: MaterializedSeed, construction: str) -> PreservationCheck:
    original_ids, original_keys = _ordered(seed)
    try:
        mutant = apply_rpvt_instance(seed, construction=construction).mutant
        mutant_ids, mutant_keys = _ordered(mutant)
    except Exception as exc:
        return PreservationCheck(construction, False, original_ids, tuple(), original_keys, tuple(), f"{type(exc).__name__}: {exc}")
    preserved = original_ids == mutant_ids
    return PreservationCheck(
        construction=construction,
        preserved=preserved,
        original_ordered_ids=original_ids,
        mutant_ordered_ids=mutant_ids,
        original_keys=original_keys,
        mutant_keys=mutant_keys,
        reason="preserved" if preserved else "ordered_ids_changed",
    )


def check_all_variants(seed: MaterializedSeed) -> tuple[PreservationCheck, ...]:
    return tuple(check_preservation(seed, construction) for construction in rpvt_variants(seed.metric, target=seed.target))


def preservation_summary(seed: MaterializedSeed) -> dict[str, object]:
    checks = check_all_variants(seed)
    return {
        "seed_id": seed.seed_id,
        "target": seed.target,
        "metric": seed.metric,
        "checked": len(checks),
        "preserved": sum(1 for check in checks if check.preserved),
        "failed": [check.construction for check in checks if not check.preserved],
    }


def _ordered(seed: MaterializedSeed) -> tuple[tuple[int, ...], tuple[float, ...]]:
    rows = []
    for candidate_id, vector in zip(seed.candidate_ids, seed.candidate_vectors):
        rows.append((ranking_key(seed.metric, seed.query_vector, vector), int(candidate_id)))
    rows.sort(key=lambda item: (-item[0], item[1]))
    return tuple(candidate_id for _, candidate_id in rows), tuple(key for key, _ in rows)
