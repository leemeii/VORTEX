from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.signatures import cluster_mismatch_payloads


@dataclass(frozen=True)
class ExperimentStats:
    artifacts: int
    attempted: int
    passed: int
    mismatches: int
    failed: int
    localized_approximation: int
    resolved_by_exact: int
    manual_contract_review: int
    signature_clusters: int
    by_target: dict[str, dict[str, int]]
    by_metric: dict[str, dict[str, int]]
    by_component: dict[str, int]
    by_rpvt: dict[str, int]


def summarize_experiment(root: Path) -> ExperimentStats:
    summaries = list(root.rglob("summary.json")) if root.exists() else []
    counters = Counter()
    by_target: dict[str, Counter] = defaultdict(Counter)
    by_metric: dict[str, Counter] = defaultdict(Counter)
    by_rpvt = Counter()
    mismatch_payloads = []

    for summary_path in summaries:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        for key in (
            "attempted",
            "passed",
            "mismatches",
            "failed",
            "localized_approximation",
            "resolved_by_exact",
            "manual_contract_review",
        ):
            counters[key] += int(payload.get(key, 0))

    for jsonl_path in root.rglob("*.jsonl") if root.exists() else []:
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                target = str(item.get("target", "unknown"))
                metric = str(item.get("metric", "unknown"))
                rpvt = str(item.get("rpvt", "unknown"))
                category = _artifact_category(jsonl_path)
                by_target[target][category] += 1
                by_metric[metric][category] += 1
                if rpvt != "unknown":
                    by_rpvt[rpvt] += 1
                if category in {"mismatches", "manual_contract_review"}:
                    mismatch_payloads.append(item)

    clusters = cluster_mismatch_payloads(mismatch_payloads)
    by_component = Counter(cluster.signature.component for cluster in clusters for _ in range(cluster.count))
    return ExperimentStats(
        artifacts=len(summaries),
        attempted=counters["attempted"],
        passed=counters["passed"],
        mismatches=counters["mismatches"],
        failed=counters["failed"],
        localized_approximation=counters["localized_approximation"],
        resolved_by_exact=counters["resolved_by_exact"],
        manual_contract_review=counters["manual_contract_review"],
        signature_clusters=len(clusters),
        by_target={key: dict(value) for key, value in sorted(by_target.items())},
        by_metric={key: dict(value) for key, value in sorted(by_metric.items())},
        by_component=dict(sorted(by_component.items())),
        by_rpvt=dict(sorted(by_rpvt.items())),
    )


def write_experiment_summary(root: Path, output_dir: Path) -> ExperimentStats:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = summarize_experiment(root)
    (output_dir / "experiment_summary.json").write_text(json.dumps(asdict(stats), indent=2, sort_keys=True) + "\n")
    (output_dir / "experiment_summary.md").write_text(_markdown(stats), encoding="utf-8")
    return stats


def _artifact_category(path: Path) -> str:
    stem = path.stem
    if stem in {
        "passed",
        "mismatches",
        "failed",
        "localized_approximation",
        "resolved_by_exact",
        "manual_contract_review",
        "valid_seeds",
        "invalid_seeds",
    }:
        return stem
    return "other"


def _markdown(stats: ExperimentStats) -> str:
    return "\n".join(
        [
            "# VORTEX Experiment Summary",
            "",
            f"- Summary artifacts: {stats.artifacts}",
            f"- Attempted: {stats.attempted}",
            f"- Passed: {stats.passed}",
            f"- Mismatches: {stats.mismatches}",
            f"- Failed: {stats.failed}",
            f"- Localized approximation: {stats.localized_approximation}",
            f"- Resolved by exact/flat: {stats.resolved_by_exact}",
            f"- Manual contract review: {stats.manual_contract_review}",
            f"- Signature clusters: {stats.signature_clusters}",
            "",
            "## By Target",
            "",
            _table(stats.by_target),
            "",
            "## By Metric",
            "",
            _table(stats.by_metric),
            "",
            "## By Component",
            "",
            _counter_table(stats.by_component),
            "",
            "## By RPVT",
            "",
            _counter_table(stats.by_rpvt),
            "",
        ]
    )


def _table(rows: dict[str, dict[str, int]]) -> str:
    if not rows:
        return "No rows."
    columns = sorted({column for values in rows.values() for column in values})
    lines = ["| Key | " + " | ".join(columns) + " |", "| --- | " + " | ".join("---" for _ in columns) + " |"]
    for key, values in rows.items():
        lines.append("| " + key + " | " + " | ".join(str(values.get(column, 0)) for column in columns) + " |")
    return "\n".join(lines)


def _counter_table(values: dict[str, int]) -> str:
    if not values:
        return "No rows."
    lines = ["| Key | Count |", "| --- | --- |"]
    for key, count in values.items():
        lines.append(f"| {key} | {count} |")
    return "\n".join(lines)
