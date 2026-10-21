from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.api_profiles import all_api_profiles
from vortex.rpvt.instances import rpvt_instance_specs
from vortex.rpvt.parameter_grid import framework_scale_parameter_grid, summarize_parameter_grid
from vortex.target_capabilities import capability_manifest
from vortex.targets import distributed_seed_counts, get_targets


@dataclass(frozen=True)
class FrameworkTable:
    name: str
    description: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, object], ...]


def build_summary_tables() -> tuple[FrameworkTable, ...]:
    return (
        _target_metric_matrix(),
        _api_mutation_matrix(),
        _rpvt_construction_matrix(),
        _rpvt_parameter_matrix(),
        _capability_matrix(),
    )


def write_summary_tables(output_dir: Path) -> tuple[FrameworkTable, ...]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = build_summary_tables()
    (output_dir / "summary_tables.json").write_text(
        json.dumps([asdict(table) for table in tables], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary_tables.md").write_text(_markdown(tables), encoding="utf-8")
    return tables


def _target_metric_matrix() -> FrameworkTable:
    counts = distributed_seed_counts()
    rows = []
    for target in get_targets():
        for metric in target.metrics:
            rows.append(
                {
                    "target": target.name,
                    "metric": metric,
                    "category": target.category,
                    "version": target.version,
                    "distributed_seed_count": counts[target.name][metric],
                }
            )
    return FrameworkTable(
        name="target_metric_matrix",
        description="Target/metric seed distribution.",
        columns=("target", "metric", "category", "version", "distributed_seed_count"),
        rows=tuple(rows),
    )


def _api_mutation_matrix() -> FrameworkTable:
    profiles = all_api_profiles()
    grouped: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    executable: Counter[tuple[str, str]] = Counter()
    for profile in profiles:
        key = (profile.target, profile.metric)
        grouped[key]["profiles"] += 1
        grouped[key][f"index:{profile.index_config.get('kind', 'unknown')}"] += 1
        grouped[key][f"quant:{profile.quantization_config.get('kind', 'none')}"] += 1
        if profile.query_config.get("filter") is not None:
            grouped[key]["query:filter"] += 1
        if profile.query_config.get("threshold") is not None:
            grouped[key]["query:threshold"] += 1
        if profile.query_config.get("search_params"):
            grouped[key]["query:search_params"] += 1
        if profile.executable:
            executable[key] += 1
    rows = []
    for key in sorted(grouped):
        target, metric = key
        counts = grouped[key]
        rows.append(
            {
                "target": target,
                "metric": metric,
                "profiles": counts["profiles"],
                "executable_profiles": executable[key],
                "index_kinds": _count_prefixed(counts, "index:"),
                "query_features": _count_prefixed(counts, "query:"),
                "quantization_kinds": _count_prefixed(counts, "quant:"),
            }
        )
    return FrameworkTable(
        name="api_mutation_matrix",
        description="DBMS API mutation profiles derived from index, query, filter, and quantization knobs.",
        columns=("target", "metric", "profiles", "executable_profiles", "index_kinds", "query_features", "quantization_kinds"),
        rows=tuple(rows),
    )


def _rpvt_construction_matrix() -> FrameworkTable:
    specs = rpvt_instance_specs()
    grouped: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for spec in specs:
        key = (spec.target, spec.metric)
        grouped[key]["instances"] += 1
        grouped[key][f"family:{spec.family}"] += 1
        for tag in spec.stress_tags:
            grouped[key][f"tag:{tag}"] += 1
    rows = []
    for key in sorted(grouped):
        target, metric = key
        counts = grouped[key]
        rows.append(
            {
                "target": target,
                "metric": metric,
                "instances": counts["instances"],
                "families": _count_prefixed(counts, "family:"),
                "stress_tags": _count_prefixed(counts, "tag:"),
            }
        )
    return FrameworkTable(
        name="rpvt_construction_matrix",
        description="RPVT construction coverage by target and metric.",
        columns=("target", "metric", "instances", "families", "stress_tags"),
        rows=tuple(rows),
    )


def _rpvt_parameter_matrix() -> FrameworkTable:
    points = framework_scale_parameter_grid(limit_per_spec=8)
    summary = summarize_parameter_grid(points)
    rows = []
    for metric, count in summary["by_metric"].items():
        rows.append({"metric": metric, "parameter_points": count})
    return FrameworkTable(
        name="rpvt_parameter_matrix",
        description="Expanded parameter points for randomized RPVT instance generation.",
        columns=("metric", "parameter_points"),
        rows=tuple(rows),
    )


def _capability_matrix() -> FrameworkTable:
    capabilities = capability_manifest()
    grouped: Counter[tuple[str, str]] = Counter()
    executable: Counter[tuple[str, str]] = Counter()
    params: dict[tuple[str, str], set[str]] = defaultdict(set)
    for capability in capabilities:
        key = (str(capability["target"]), str(capability["component"]))
        grouped[key] += 1
        if capability["executable"]:
            executable[key] += 1
        params[key].update(str(param) for param in capability["params"])
    rows = [
        {
            "target": target,
            "component": component,
            "capabilities": grouped[(target, component)],
            "executable": executable[(target, component)],
            "parameters": len(params[(target, component)]),
        }
        for target, component in sorted(grouped)
    ]
    return FrameworkTable(
        name="capability_matrix",
        description="Documented target API capabilities used by generation, validation, and audit.",
        columns=("target", "component", "capabilities", "executable", "parameters"),
        rows=tuple(rows),
    )


def _count_prefixed(counter: Counter[str], prefix: str) -> str:
    parts = []
    for key in sorted(counter):
        if key.startswith(prefix):
            parts.append(f"{key[len(prefix):]}={counter[key]}")
    return ", ".join(parts)


def _markdown(tables: tuple[FrameworkTable, ...]) -> str:
    lines = ["# VORTEX Summary Tables", ""]
    for table in tables:
        lines.extend([f"## {table.name}", "", table.description, ""])
        lines.append("| " + " | ".join(table.columns) + " |")
        lines.append("| " + " | ".join("---" for _ in table.columns) + " |")
        for row in table.rows:
            lines.append("| " + " | ".join(str(row.get(column, "")) for column in table.columns) + " |")
        lines.append("")
    return "\n".join(lines)
