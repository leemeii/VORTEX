from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from vortex.seeds import iter_seed_records, seed_to_json
from vortex.targets import distributed_seed_counts, get_targets, total_distributed_seed_count


@dataclass(frozen=True)
class CorpusSummary:
    output_dir: Path
    generated_total_records: int
    total_distributed_seed_count: int

    @property
    def total_records(self) -> int:
        return self.generated_total_records


def write_seed_corpus(
    output_dir: Path,
    limit_per_metric: int | None = None,
    part_size: int = 10_000,
    configs_per_query: int = 1,
) -> CorpusSummary:
    if part_size <= 0:
        raise ValueError("part_size must be positive")
    if configs_per_query <= 0:
        raise ValueError("configs_per_query must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_total = 0
    generated_counts: dict[str, dict[str, int]] = {}

    for target in get_targets():
        generated_counts[target.name] = {}
        for metric in target.metrics:
            records = iter_seed_records(
                target.name,
                metric,
                limit=limit_per_metric,
                configs_per_query=configs_per_query,
            )
            count = _write_metric_parts(output_dir / target.name / metric, records, part_size)
            generated_counts[target.name][metric] = count
            generated_total += count

    summary = CorpusSummary(
        output_dir=output_dir,
        generated_total_records=generated_total,
        total_distributed_seed_count=total_distributed_seed_count(),
    )
    _write_manifest(output_dir, generated_counts, summary, configs_per_query)
    return summary


def _write_metric_parts(metric_dir: Path, records, part_size: int) -> int:
    metric_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    part_index = 0
    current_file = None
    try:
        for record in records:
            if count % part_size == 0:
                if current_file is not None:
                    current_file.close()
                current_file = (metric_dir / f"part-{part_index:05d}.jsonl").open("w", encoding="utf-8")
                part_index += 1
            current_file.write(seed_to_json(record) + "\n")
            count += 1
    finally:
        if current_file is not None:
            current_file.close()
    return count


def _write_manifest(
    output_dir: Path,
    generated_counts: dict[str, dict[str, int]],
    summary: CorpusSummary,
    configs_per_query: int,
) -> None:
    manifest = {
        "seed_format": "jsonl",
        "seed_vectors_embedded": False,
        "generated_total_records": summary.generated_total_records,
        "total_distributed_seed_count": summary.total_distributed_seed_count,
        "configs_per_query": configs_per_query,
        "target_distribution": distributed_seed_counts(),
        "generated_distribution": generated_counts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
