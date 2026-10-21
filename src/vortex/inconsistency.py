from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Protocol

from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.rpvt import apply_rpvt_instance, rpvt_registry


class InconsistencyAdapter(Protocol):
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        ...


@dataclass(frozen=True)
class InconsistencyValidationSummary:
    attempted: int
    localized_approximation: int
    resolved_by_exact: int
    manual_contract_review: int
    failed: int


@dataclass(frozen=True)
class EscalationResult:
    level: str
    passed: bool
    seed_id: str
    mutant_seed_id: str
    original_ordered_ids: list[int]
    mutant_ordered_ids: list[int]
    original_scores: list[float]
    mutant_scores: list[float]
    rpvt_params: dict[str, object]
    rpvt_key_map: str
    rpvt_validity_checks: list[dict[str, object]]
    index_config: dict[str, object]
    query_config: dict[str, object]
    quantization_config: dict[str, object]


def validate_inconsistencies(
    seeds: Iterable[MaterializedSeed],
    output_dir: Path,
    adapter: InconsistencyAdapter,
) -> InconsistencyValidationSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    attempted = localized_approximation = resolved_by_exact = manual_contract_review = failed = 0
    with (
        (output_dir / "localized_approximation.jsonl").open("w", encoding="utf-8") as localized_out,
        (output_dir / "resolved_by_exact.jsonl").open("w", encoding="utf-8") as resolved_out,
        (output_dir / "manual_contract_review.jsonl").open("w", encoding="utf-8") as review_out,
        (output_dir / "failed.jsonl").open("w", encoding="utf-8") as failed_out,
    ):
        for seed in seeds:
            attempted += 1
            try:
                trace = _run_escalation_trace(seed, adapter)
                payload = _case_payload(seed, trace)
                if not trace:
                    failed += 1
                    failed_out.write(json.dumps({**payload, "error": "empty_escalation_trace"}, sort_keys=True) + "\n")
                elif _original_mismatch_resolved(trace):
                    localized_approximation += 1
                    localized_out.write(json.dumps(payload, sort_keys=True) + "\n")
                elif trace[-1].passed:
                    resolved_by_exact += 1
                    resolved_out.write(json.dumps(payload, sort_keys=True) + "\n")
                else:
                    manual_contract_review += 1
                    review_out.write(json.dumps(payload, sort_keys=True) + "\n")
            except Exception as exc:
                failed += 1
                failed_out.write(
                    json.dumps(
                        {
                            "seed_id": seed.seed_id,
                            "target": seed.target,
                            "metric": seed.metric,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    summary = InconsistencyValidationSummary(
        attempted=attempted,
        localized_approximation=localized_approximation,
        resolved_by_exact=resolved_by_exact,
        manual_contract_review=manual_contract_review,
        failed=failed,
    )
    (output_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n")
    return summary


def _run_escalation_trace(seed: MaterializedSeed, adapter: InconsistencyAdapter) -> list[EscalationResult]:
    trace = []
    for level_seed in accuracy_escalation_plan(seed):
        rpvt = apply_rpvt_instance(level_seed)
        mutant = rpvt.mutant
        original = adapter.run_seed(level_seed)
        transformed = adapter.run_seed(mutant)
        trace.append(
            EscalationResult(
                level=str(level_seed.query_config.get("accuracy_level", "original")),
                passed=original.ordered_ids == transformed.ordered_ids,
                seed_id=level_seed.seed_id,
                mutant_seed_id=mutant.seed_id,
                original_ordered_ids=original.ordered_ids,
                mutant_ordered_ids=transformed.ordered_ids,
                original_scores=original.scores,
                mutant_scores=transformed.scores,
                rpvt_params=rpvt.params,
                rpvt_key_map=rpvt.key_map,
                rpvt_validity_checks=[item.__dict__ for item in rpvt.validity_checks],
                index_config=level_seed.index_config,
                query_config=level_seed.query_config,
                quantization_config=level_seed.quantization_config,
            )
        )
    return trace


def accuracy_escalation_plan(seed: MaterializedSeed) -> list[MaterializedSeed]:
    return [
        _with_accuracy_level(seed, "observed"),
        _expanded_search(seed),
        _rescored_quantization(seed),
        _no_quantization(seed),
        _exact_or_flat(seed),
    ]


def _original_mismatch_resolved(trace: list[EscalationResult]) -> bool:
    if not trace or trace[0].passed:
        return False
    return any(result.passed for result in trace[1:-1])


def _case_payload(seed: MaterializedSeed, trace: list[EscalationResult]) -> dict[str, object]:
    return {
        "seed_id": seed.seed_id,
        "target": seed.target,
        "metric": seed.metric,
        "rpvt": rpvt_registry()[(seed.target, seed.metric)].construction,
        "classification": _classification(trace),
        "validation_principle": "Section 4.3: localize approximation effects, then require documented-contract review",
        "trace": [asdict(result) for result in trace],
    }


def _classification(trace: list[EscalationResult]) -> str:
    if not trace:
        return "failed"
    if _original_mismatch_resolved(trace):
        return "localized_approximation_effect"
    if trace[-1].passed:
        return "resolved_by_exact_or_flat"
    return "needs_manual_documented_contract_review"


def _expanded_search(seed: MaterializedSeed) -> MaterializedSeed:
    query_config = _copied_query_config(seed, "expanded_search")
    search_params = dict(query_config.get("search_params") if isinstance(query_config.get("search_params"), dict) else {})
    if seed.target == "qdrant":
        search_params.update({"exact": False, "hnsw_ef": 1024})
    elif seed.target in {"milvus", "weaviate"}:
        search_params.update({"ef": 1024, "nprobe": 1024})
    elif seed.target == "faiss":
        search_params.update({"efSearch": 1024, "nprobe": 1024})
    query_config["search_params"] = search_params
    return replace(seed, query_config=query_config)


def _rescored_quantization(seed: MaterializedSeed) -> MaterializedSeed:
    query_config = _copied_query_config(seed, "rescored_quantization")
    quantization_config = _copied_quantization_config(seed)
    params = dict(quantization_config.get("params") if isinstance(quantization_config.get("params"), dict) else {})
    if quantization_config.get("kind") != "none":
        params.update({"rescore": True, "oversampling": 8.0, "rescore_limit": max(seed.top_k * 10, 100)})
    quantization_config["params"] = params
    return replace(seed, query_config=query_config, quantization_config=quantization_config)


def _no_quantization(seed: MaterializedSeed) -> MaterializedSeed:
    query_config = _copied_query_config(seed, "no_quantization")
    return replace(seed, query_config=query_config, quantization_config={"kind": "none", "params": {}})


def _exact_or_flat(seed: MaterializedSeed) -> MaterializedSeed:
    query_config = _copied_query_config(seed, "exact_or_flat")
    query_config["search_params"] = _exact_search_params(seed)
    index_config = {"kind": "binary_flat" if seed.metric in {"hamming", "jaccard"} else "flat", "params": {}}
    return replace(
        seed,
        index_config=index_config,
        query_config=query_config,
        quantization_config={"kind": "none", "params": {}},
    )


def _exact_search_params(seed: MaterializedSeed) -> dict[str, object]:
    if seed.target == "qdrant":
        return {"exact": True}
    if seed.target == "faiss":
        return {}
    if seed.target == "milvus":
        return {}
    if seed.target == "weaviate":
        return {}
    return {}


def _with_accuracy_level(seed: MaterializedSeed, level: str) -> MaterializedSeed:
    return replace(seed, query_config=_copied_query_config(seed, level))


def _copied_query_config(seed: MaterializedSeed, level: str) -> dict[str, object]:
    query_config = dict(seed.query_config)
    query_config["accuracy_level"] = level
    return query_config


def _copied_quantization_config(seed: MaterializedSeed) -> dict[str, object]:
    quantization_config = dict(seed.quantization_config)
    params = quantization_config.get("params")
    quantization_config["params"] = dict(params) if isinstance(params, dict) else {}
    return quantization_config
