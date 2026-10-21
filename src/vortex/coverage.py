from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from vortex.seeds import SeedRecord
from vortex.target_capabilities import capability_manifest
from vortex.rpvt.instances import instance_catalog_payload
from vortex.rpvt.stress_suites import stress_suite_payload
from vortex.api_profiles import all_api_profiles
from vortex.data_units import data_unit_profiles
from vortex.rpvt.construction_docs import construction_docs
from vortex.rpvt.policy import policy_manifest
from vortex.rpvt.theory import audit_all_theory, theory_summary


@dataclass(frozen=True)
class CoverageSummary:
    seeds: int
    targets: dict[str, int]
    target_metrics: dict[str, int]
    index_kinds: dict[str, int]
    query_features: dict[str, int]
    quantization_kinds: dict[str, int]
    capabilities: dict[str, int]
    rpvt_constructions: dict[str, int]


def summarize_seed_coverage(records: Iterable[SeedRecord], rpvt_constructions: tuple[str, ...] = ()) -> CoverageSummary:
    target_counts = Counter()
    target_metric_counts = Counter()
    index_counts = Counter()
    query_counts = Counter()
    quantization_counts = Counter()
    capability_counts = Counter()
    seed_count = 0

    for record in records:
        seed_count += 1
        target_counts[record.target] += 1
        target_metric_counts[f"{record.target}/{record.metric}"] += 1
        index_counts[str(record.index_config.get("kind", "unknown"))] += 1
        quantization_counts[str(record.quantization_config.get("kind", "unknown"))] += 1
        for feature in _query_features(record):
            query_counts[feature] += 1
        for capability in _covered_capabilities(record):
            capability_counts[capability] += 1

    rpvt_counts = Counter(rpvt_constructions)
    return CoverageSummary(
        seeds=seed_count,
        targets=dict(sorted(target_counts.items())),
        target_metrics=dict(sorted(target_metric_counts.items())),
        index_kinds=dict(sorted(index_counts.items())),
        query_features=dict(sorted(query_counts.items())),
        quantization_kinds=dict(sorted(quantization_counts.items())),
        capabilities=dict(sorted(capability_counts.items())),
        rpvt_constructions=dict(sorted(rpvt_counts.items())),
    )


def write_coverage_report(summary: CoverageSummary, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "coverage_summary.json").write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n")
    (output_dir / "capability_catalog.json").write_text(json.dumps(capability_manifest(), indent=2, sort_keys=True) + "\n")
    (output_dir / "rpvt_instance_catalog.json").write_text(
        json.dumps(instance_catalog_payload(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "rpvt_stress_suites.json").write_text(
        json.dumps(stress_suite_payload(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "rpvt_policy_manifest.json").write_text(
        json.dumps(policy_manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "rpvt_construction_docs.json").write_text(
        json.dumps([asdict(doc) for doc in construction_docs()], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    theory_audits = audit_all_theory()
    (output_dir / "rpvt_theory_audit.json").write_text(
        json.dumps(
            {"summary": theory_summary(theory_audits), "audits": [asdict(audit) for audit in theory_audits]},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "api_profiles.json").write_text(
        json.dumps([asdict(profile) for profile in all_api_profiles()], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "data_unit_profiles.json").write_text(
        json.dumps([asdict(profile) for profile in data_unit_profiles()], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def summarize_artifact_coverage(artifact_dir: Path) -> CoverageSummary:
    rpvt_counts = Counter()
    target_counts = Counter()
    target_metric_counts = Counter()
    index_counts = Counter()
    query_counts = Counter()
    quantization_counts = Counter()
    capability_counts = Counter()
    seeds = 0

    for path in _jsonl_files(artifact_dir):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                if "seed_id" not in payload:
                    continue
                seeds += 1
                target = str(payload.get("target", "unknown"))
                metric = str(payload.get("metric", "unknown"))
                target_counts[target] += 1
                target_metric_counts[f"{target}/{metric}"] += 1
                if "rpvt" in payload:
                    rpvt_counts[str(payload["rpvt"])] += 1
                trace = payload.get("trace")
                if isinstance(trace, list):
                    for item in trace:
                        _count_configs(item, index_counts, query_counts, quantization_counts, capability_counts)
                else:
                    _count_configs(payload, index_counts, query_counts, quantization_counts, capability_counts)

    return CoverageSummary(
        seeds=seeds,
        targets=dict(sorted(target_counts.items())),
        target_metrics=dict(sorted(target_metric_counts.items())),
        index_kinds=dict(sorted(index_counts.items())),
        query_features=dict(sorted(query_counts.items())),
        quantization_kinds=dict(sorted(quantization_counts.items())),
        capabilities=dict(sorted(capability_counts.items())),
        rpvt_constructions=dict(sorted(rpvt_counts.items())),
    )


def _query_features(record: SeedRecord) -> list[str]:
    features = []
    if record.query_config.get("filter") is not None:
        features.append("filter")
    if record.query_config.get("threshold") is not None:
        features.append("threshold")
    if record.query_config.get("search_params"):
        features.append("search_params")
    fields = record.query_config.get("returned_fields")
    if isinstance(fields, list):
        for field in fields:
            features.append(f"return_{field}")
    return features


def _covered_capabilities(record: SeedRecord) -> list[str]:
    names = []
    for config_name, config in (
        ("index", record.index_config),
        ("query", record.query_config),
        ("quantization", record.quantization_config),
    ):
        covered = config.get("covered_capabilities")
        if isinstance(covered, list):
            names.extend(f"{record.target}/{config_name}/{name}" for name in covered)
    return names


def _jsonl_files(path: Path) -> list[Path]:
    if path.is_file() and path.suffix == ".jsonl":
        return [path]
    if not path.exists():
        return []
    return sorted(path.rglob("*.jsonl"))


def _count_configs(payload, index_counts, query_counts, quantization_counts, capability_counts) -> None:
    index_config = payload.get("index_config")
    if isinstance(index_config, dict):
        index_counts[str(index_config.get("kind", "unknown"))] += 1
        _count_covered(index_config, "index", capability_counts)
    query_config = payload.get("query_config")
    if isinstance(query_config, dict):
        if query_config.get("filter") is not None:
            query_counts["filter"] += 1
        if query_config.get("threshold") is not None:
            query_counts["threshold"] += 1
        if query_config.get("search_params"):
            query_counts["search_params"] += 1
        _count_covered(query_config, "query", capability_counts)
    quantization_config = payload.get("quantization_config")
    if isinstance(quantization_config, dict):
        quantization_counts[str(quantization_config.get("kind", "unknown"))] += 1
        _count_covered(quantization_config, "quantization", capability_counts)


def _count_covered(config: dict[str, object], component: str, capability_counts) -> None:
    covered = config.get("covered_capabilities")
    if isinstance(covered, list):
        for name in covered:
            capability_counts[f"{component}/{name}"] += 1
