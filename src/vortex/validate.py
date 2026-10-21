from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from vortex.materialize import MaterializedSeed, materialize_seed
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.seeds import SeedRecord


class SeedExecutionAdapter(Protocol):
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        ...


@dataclass(frozen=True)
class ValidationSummary:
    seed_file: Path
    output_dir: Path
    attempted: int
    validated: int
    failed: int


def validate_seed_file(
    seed_file: Path,
    raw_dir: Path,
    output_dir: Path,
    adapter: SeedExecutionAdapter,
    limit: int,
    candidate_count: int | None = None,
) -> ValidationSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    attempted = 0
    validated = 0
    failed = 0

    with (
        seed_file.open("r", encoding="utf-8") as seeds,
        (output_dir / "validated.jsonl").open("w", encoding="utf-8") as validated_out,
        (output_dir / "failed.jsonl").open("w", encoding="utf-8") as failed_out,
    ):
        for line in seeds:
            if attempted >= limit:
                break
            attempted += 1
            record = _seed_record_from_json(line)
            try:
                materialized = materialize_seed(record, raw_dir, candidate_count=candidate_count)
                result = adapter.run_seed(materialized)
                validated_out.write(
                    json.dumps(
                        {
                            "seed_id": record.seed_id,
                            "target": record.target,
                            "metric": record.metric,
                            "dataset": record.dataset,
                            "ordered_ids": result.ordered_ids,
                            "scores": result.scores,
                            "raw": result.raw,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                validated += 1
            except Exception as exc:
                failed_out.write(
                    json.dumps(
                        {
                            "seed_id": record.seed_id,
                            "target": record.target,
                            "metric": record.metric,
                            "dataset": record.dataset,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                failed += 1

    summary = ValidationSummary(seed_file, output_dir, attempted, validated, failed)
    (output_dir / "summary.json").write_text(
        json.dumps(_summary_payload(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _seed_record_from_json(line: str) -> SeedRecord:
    payload = json.loads(line)
    return SeedRecord(**payload)


def _summary_payload(summary: ValidationSummary) -> dict[str, object]:
    payload = asdict(summary)
    payload["seed_file"] = str(summary.seed_file)
    payload["output_dir"] = str(summary.output_dir)
    return payload
