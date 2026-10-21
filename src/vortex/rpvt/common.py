from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from vortex.materialize import MaterializedSeed


@dataclass(frozen=True)
class RPVTValidity:
    condition: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RPVTApplication:
    mutant: MaterializedSeed
    construction: str
    params: dict[str, Any]
    validity_checks: tuple[RPVTValidity, ...]
    key_map: str
    source: str = "Table 2"


def replace_vectors(
    seed: MaterializedSeed,
    construction: str,
    dimension: int,
    query: list[float] | list[int],
    vectors: list[list[float]] | list[list[int]],
) -> MaterializedSeed:
    return replace(
        seed,
        seed_id=f"{seed.seed_id}/mutant/{construction}",
        vector_dimension=dimension,
        query_vector=query,
        candidate_vectors=vectors,
    )


def application(
    seed: MaterializedSeed,
    construction: str,
    dimension: int,
    query: list[float] | list[int],
    vectors: list[list[float]] | list[list[int]],
    params: dict[str, Any],
    validity_checks: tuple[RPVTValidity, ...],
    key_map: str,
) -> RPVTApplication:
    return RPVTApplication(
        mutant=replace_vectors(seed, construction, dimension, query, vectors),
        construction=construction,
        params=params,
        validity_checks=validity_checks,
        key_map=key_map,
    )


def check(condition: str, passed: bool, detail: str) -> RPVTValidity:
    return RPVTValidity(condition=condition, passed=passed, detail=detail)


def all_passed(checks: tuple[RPVTValidity, ...]) -> bool:
    return all(item.passed for item in checks)
