from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactFile:
    path: str
    records: int
    targets: tuple[str, ...]
    metrics: tuple[str, ...]
    statuses: tuple[str, ...]
    categories: tuple[str, ...]


@dataclass(frozen=True)
class ArtifactIndex:
    root: str
    files: int
    records: int
    by_target_metric: dict[str, int]
    by_status: dict[str, int]
    by_category: dict[str, int]
    artifact_files: tuple[ArtifactFile, ...]


def index_artifacts(root: Path) -> ArtifactIndex:
    files = []
    by_target_metric: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    total_records = 0
    for path in _jsonl_files(root):
        file_records = 0
        targets = set()
        metrics = set()
        statuses = set()
        categories = set()
        for payload in _read_jsonl(path):
            file_records += 1
            total_records += 1
            target = str(payload.get("target", "unknown"))
            metric = str(payload.get("metric", "unknown"))
            status = _payload_status(payload, path)
            category = _payload_category(payload, path)
            targets.add(target)
            metrics.add(metric)
            statuses.add(status)
            categories.add(category)
            by_target_metric[f"{target}/{metric}"] += 1
            by_status[status] += 1
            by_category[category] += 1
        if file_records:
            files.append(
                ArtifactFile(
                    path=str(path.relative_to(root)),
                    records=file_records,
                    targets=tuple(sorted(targets)),
                    metrics=tuple(sorted(metrics)),
                    statuses=tuple(sorted(statuses)),
                    categories=tuple(sorted(categories)),
                )
            )
    return ArtifactIndex(
        root=str(root),
        files=len(files),
        records=total_records,
        by_target_metric=dict(sorted(by_target_metric.items())),
        by_status=dict(sorted(by_status.items())),
        by_category=dict(sorted(by_category.items())),
        artifact_files=tuple(files),
    )


def write_artifact_index(root: Path, output_dir: Path) -> ArtifactIndex:
    output_dir.mkdir(parents=True, exist_ok=True)
    index = index_artifacts(root)
    (output_dir / "artifact_index.json").write_text(json.dumps(asdict(index), indent=2, sort_keys=True) + "\n")
    (output_dir / "artifact_index.md").write_text(_markdown(index), encoding="utf-8")
    return index


def _jsonl_files(root: Path) -> tuple[Path, ...]:
    if root.is_file() and root.suffix == ".jsonl":
        return (root,)
    if not root.exists():
        return ()
    return tuple(sorted(path for path in root.rglob("*.jsonl") if ".git" not in path.parts))


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _status_from_filename(path: Path) -> str:
    statuses = {
        "passed",
        "mismatches",
        "failed",
        "validated",
        "valid_seeds",
        "invalid_seeds",
        "localized_approximation",
        "resolved_by_exact",
        "manual_contract_review",
    }
    return path.stem if path.stem in statuses else "unknown"


def _category_from_filename(path: Path) -> str:
    if path.stem == "api_validation_reports":
        return "api_validation"
    if path.stem in {"localized_approximation", "resolved_by_exact", "manual_contract_review"}:
        return path.stem
    if path.stem == "mismatches":
        return "candidate_bug"
    if path.stem == "failed":
        return "execution_failure"
    return "unknown"


def _payload_status(payload: dict[str, object], path: Path) -> str:
    if "status" in payload:
        return str(payload["status"])
    if "oracle_status" in payload:
        return str(payload["oracle_status"])
    if "valid" in payload and isinstance(payload["valid"], bool):
        return "valid" if payload["valid"] else "invalid"
    return _status_from_filename(path)


def _payload_category(payload: dict[str, object], path: Path) -> str:
    if "category" in payload:
        return str(payload["category"])
    if "validation_category" in payload:
        return str(payload["validation_category"])
    return _category_from_filename(path)


def _markdown(index: ArtifactIndex) -> str:
    lines = [
        "# Artifact Index",
        "",
        f"Root: `{index.root}`",
        f"Files: {index.files}",
        f"Records: {index.records}",
        "",
        "## Files",
        "",
        "| Path | Records | Targets | Metrics | Statuses | Categories |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in index.artifact_files:
        lines.append(
            "| "
            + " | ".join(
                [
                    item.path,
                    str(item.records),
                    ", ".join(item.targets),
                    ", ".join(item.metrics),
                    ", ".join(item.statuses),
                    ", ".join(item.categories),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Status Counts", "", *_counter_lines(index.by_status)])
    lines.extend(["", "## Category Counts", "", *_counter_lines(index.by_category)])
    return "\n".join(lines) + "\n"


def _counter_lines(values: dict[str, int]) -> list[str]:
    if not values:
        return ["No records."]
    return [f"- `{key}`: {value}" for key, value in values.items()]
