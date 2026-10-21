from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Protocol

from vortex.materialize import MaterializedSeed
from vortex.oracle import decide_metamorphic_relation, explain_decision
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.rpvt import apply_rpvt_instance, rpvt_registry
from vortex.seed_filter import validate_materialized_seed


class CampaignAdapter(Protocol):
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        ...


@dataclass(frozen=True)
class CampaignSummary:
    attempted: int
    valid: int
    invalid: int
    passed: int
    mismatches: int
    failed: int


def run_campaign(
    seeds: Iterable[MaterializedSeed],
    output_dir: Path,
    adapter: CampaignAdapter,
    constructions: tuple[str, ...] | None = None,
) -> CampaignSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    attempted = valid = invalid = passed = mismatches = failed = 0
    with (
        (output_dir / "valid_seeds.jsonl").open("w", encoding="utf-8") as valid_out,
        (output_dir / "invalid_seeds.jsonl").open("w", encoding="utf-8") as invalid_out,
        (output_dir / "passed.jsonl").open("w", encoding="utf-8") as passed_out,
        (output_dir / "mismatches.jsonl").open("w", encoding="utf-8") as mismatch_out,
        (output_dir / "failed.jsonl").open("w", encoding="utf-8") as failed_out,
    ):
        for seed in seeds:
            attempted += 1
            validity = validate_materialized_seed(seed)
            if not validity.valid:
                invalid += 1
                invalid_out.write(
                    json.dumps(
                        {
                            "seed_id": seed.seed_id,
                            "target": seed.target,
                            "metric": seed.metric,
                            "reason": validity.reason,
                            "ordered_ids": validity.ordered_ids[: seed.top_k + 1],
                            "ranking_keys": validity.ranking_keys[: seed.top_k + 1],
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                continue
            valid += 1
            valid_out.write(
                json.dumps(
                    {
                        "seed_id": seed.seed_id,
                        "target": seed.target,
                        "metric": seed.metric,
                        "ordered_ids": validity.ordered_ids[: seed.top_k + 1],
                        "ranking_keys": validity.ranking_keys[: seed.top_k + 1],
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            for construction in _selected_constructions(seed, constructions):
                try:
                    rpvt = apply_rpvt_instance(seed, construction=construction)
                    mutant = rpvt.mutant
                    original = adapter.run_seed(seed)
                    transformed = adapter.run_seed(mutant)
                    decision = decide_metamorphic_relation(seed.target, seed.metric, original, transformed, seed.top_k)
                    payload = {
                        "seed_id": seed.seed_id,
                        "mutant_seed_id": mutant.seed_id,
                        "target": seed.target,
                        "metric": seed.metric,
                        "rpvt": construction,
                        "rpvt_params": rpvt.params,
                        "rpvt_key_map": rpvt.key_map,
                        "rpvt_validity_checks": [item.__dict__ for item in rpvt.validity_checks],
                        "seed_dimension": seed.vector_dimension,
                        "mutant_dimension": mutant.vector_dimension,
                        "original_ordered_ids": original.ordered_ids,
                        "mutant_ordered_ids": transformed.ordered_ids,
                        "original_scores": original.scores,
                        "mutant_scores": transformed.scores,
                        "oracle": explain_decision(decision),
                    }
                    if decision.passed:
                        passed += 1
                        passed_out.write(json.dumps(payload, sort_keys=True) + "\n")
                    else:
                        mismatches += 1
                        mismatch_out.write(json.dumps(payload, sort_keys=True) + "\n")
                except Exception as exc:
                    failed += 1
                    failed_out.write(
                        json.dumps(
                            {
                                "seed_id": seed.seed_id,
                                "target": seed.target,
                                "metric": seed.metric,
                                "rpvt": construction,
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
    summary = CampaignSummary(attempted, valid, invalid, passed, mismatches, failed)
    (output_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n")
    return summary


def _selected_constructions(seed: MaterializedSeed, constructions: tuple[str, ...] | None) -> tuple[str, ...]:
    if constructions is not None:
        return constructions
    return (rpvt_registry()[(seed.target, seed.metric)].construction,)
