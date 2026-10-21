from __future__ import annotations
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol
from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.rpvt import apply_rpvt_instance
class ReductionAdapter(Protocol):
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        ...
@dataclass(frozen=True)
class ReductionStep:
    name: str
    accepted: bool
    candidate_count: int
    dimension: int
    top_k: int
    detail: str
@dataclass(frozen=True)
class ReductionResult:
    seed_id: str
    target: str
    metric: str
    rpvt: str
    preserved_mismatch: bool
    original_candidate_count: int
    reduced_candidate_count: int
    original_dimension: int
    reduced_dimension: int
    original_top_k: int
    reduced_top_k: int
    steps: list[ReductionStep]
    reduced_seed: dict[str, object]
def reduce_mismatch_case(
    seed: MaterializedSeed,
    adapter: ReductionAdapter,
    construction: str | None = None,
) -> ReductionResult:
    rpvt = apply_rpvt_instance(seed, construction=construction)
    selected = rpvt.construction
    current = seed
    steps: list[ReductionStep] = []
    original_mismatch = _mismatches(current, adapter, selected)
    if not original_mismatch:
        return _result(seed, current, selected, False, steps)
    for reducer in (
        _reduce_top_k,
        _remove_threshold,
        _remove_filter,
        _disable_quantization,
        _flatten_index,
        _halve_candidates,
        _trim_dimensions,
        _minimize_candidates_to_topk_boundary,
    ):
        candidate, detail = reducer(current)
        if candidate == current:
            steps.append(_step(reducer.__name__, False, current, "no_change"))
            continue
        accepted = _mismatches(candidate, adapter, selected)
        if accepted:
            current = candidate
        steps.append(_step(reducer.__name__, accepted, current, detail))
    return _result(seed, current, selected, _mismatches(current, adapter, selected), steps)
def reduce_mismatch_cases(
    seeds: list[MaterializedSeed],
    output_dir: Path,
    adapter: ReductionAdapter,
    construction: str | None = None,
) -> list[ReductionResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [reduce_mismatch_case(seed, adapter, construction=construction) for seed in seeds]
    with (output_dir / "reduced_cases.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(_jsonable_result(result), sort_keys=True) + "\n")
    summary = {
        "attempted": len(results),
        "preserved_mismatch": sum(1 for result in results if result.preserved_mismatch),
        "resolved_during_reduction": sum(1 for result in results if not result.preserved_mismatch),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return results
def _mismatches(seed: MaterializedSeed, adapter: ReductionAdapter, construction: str) -> bool:
    mutant = apply_rpvt_instance(seed, construction=construction).mutant
    original = adapter.run_seed(seed)
    transformed = adapter.run_seed(mutant)
    return original.ordered_ids != transformed.ordered_ids
def _reduce_top_k(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    if seed.top_k <= 1:
        return seed, "top_k_already_minimal"
    return replace(seed, top_k=max(1, seed.top_k // 2)), "halve_top_k"
def _remove_threshold(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    if seed.query_config.get("threshold") is None:
        return seed, "no_threshold"
    query_config = dict(seed.query_config)
    query_config["threshold"] = None
    return replace(seed, query_config=query_config), "remove_threshold"
def _remove_filter(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    if seed.query_config.get("filter") is None:
        return seed, "no_filter"
    query_config = dict(seed.query_config)
    query_config["filter"] = None
    return replace(seed, query_config=query_config), "remove_filter"
def _disable_quantization(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    if seed.quantization_config.get("kind") == "none":
        return seed, "no_quantization"
    return replace(seed, quantization_config={"kind": "none", "params": {}}), "disable_quantization"
def _flatten_index(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    kind = "binary_flat" if seed.metric in {"hamming", "jaccard"} else "flat"
    if seed.index_config.get("kind") == kind:
        return seed, "already_flat"
    query_config = dict(seed.query_config)
    query_config["search_params"] = {}
    return replace(seed, index_config={"kind": kind, "params": {}}, query_config=query_config), "flatten_index"
def _halve_candidates(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    minimum = seed.top_k + 1
    if len(seed.candidate_ids) <= minimum:
        return seed, "candidate_count_already_minimal"
    keep = max(minimum, len(seed.candidate_ids) // 2)
    return _slice_candidates(seed, keep), f"keep_first_{keep}_candidates"
def _minimize_candidates_to_topk_boundary(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    keep = seed.top_k + 1
    if len(seed.candidate_ids) <= keep:
        return seed, "candidate_count_already_topk_plus_one"
    return _slice_candidates(seed, keep), f"keep_topk_plus_one_{keep}"
def _trim_dimensions(seed: MaterializedSeed) -> tuple[MaterializedSeed, str]:
    if seed.metric in {"hamming", "jaccard"} or seed.vector_dimension <= 2:
        return seed, "dimension_not_trimmable"
    keep = max(2, seed.vector_dimension // 2)
    return replace(
        seed,
        vector_dimension=keep,
        query_vector=seed.query_vector[:keep],
        candidate_vectors=[vector[:keep] for vector in seed.candidate_vectors],
    ), f"keep_first_{keep}_dimensions"
def _slice_candidates(seed: MaterializedSeed, keep: int) -> MaterializedSeed:
    return replace(
        seed,
        candidate_ids=seed.candidate_ids[:keep],
        candidate_vectors=seed.candidate_vectors[:keep],
        candidate_payloads=seed.candidate_payloads[:keep] if seed.candidate_payloads else [],
    )
def _step(name: str, accepted: bool, seed: MaterializedSeed, detail: str) -> ReductionStep:
    return ReductionStep(
        name=name,
        accepted=accepted,
        candidate_count=len(seed.candidate_ids),
        dimension=seed.vector_dimension,
        top_k=seed.top_k,
        detail=detail,
    )
def _result(
    original: MaterializedSeed,
    reduced: MaterializedSeed,
    construction: str,
    preserved_mismatch: bool,
    steps: list[ReductionStep],
) -> ReductionResult:
    return ReductionResult(
        seed_id=original.seed_id,
        target=original.target,
        metric=original.metric,
        rpvt=construction,
        preserved_mismatch=preserved_mismatch,
        original_candidate_count=len(original.candidate_ids),
        reduced_candidate_count=len(reduced.candidate_ids),
        original_dimension=original.vector_dimension,
        reduced_dimension=reduced.vector_dimension,
        original_top_k=original.top_k,
        reduced_top_k=reduced.top_k,
        steps=steps,
        reduced_seed=_seed_payload(reduced),
    )
def _seed_payload(seed: MaterializedSeed) -> dict[str, object]:
    return {
        "seed_id": seed.seed_id,
        "target": seed.target,
        "metric": seed.metric,
        "dataset": seed.dataset,
        "query_index": seed.query_index,
        "top_k": seed.top_k,
        "vector_dimension": seed.vector_dimension,
        "query_vector": seed.query_vector,
        "candidate_ids": seed.candidate_ids,
        "candidate_vectors": seed.candidate_vectors,
        "index_config": seed.index_config,
        "query_config": seed.query_config,
        "quantization_config": seed.quantization_config,
        "candidate_payloads": seed.candidate_payloads,
    }
def _jsonable_result(result: ReductionResult) -> dict[str, object]:
    payload = asdict(result)
    payload["steps"] = [asdict(step) for step in result.steps]
    return payload
