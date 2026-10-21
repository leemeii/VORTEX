from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class FailureClassification:
    category: str
    severity: str
    confidence: str
    signals: tuple[str, ...]
    next_action: str


@dataclass(frozen=True)
class FailureSummary:
    total: int
    by_category: dict[str, int]
    by_severity: dict[str, int]
    by_target_metric: dict[str, int]
    next_actions: dict[str, int]


def classify_failure(payload: dict[str, object]) -> FailureClassification:
    signals: list[str] = []
    if payload.get("exception") or payload.get("error"):
        signals.append("execution exception or adapter failure")
        return FailureClassification("execution_failure", "medium", "high", tuple(signals), "stabilize adapter or DBMS runtime")

    category = str(payload.get("validation_category", ""))
    if category == "localized_approximation":
        signals.append("mismatch disappears under stronger approximation controls")
        return FailureClassification("approximation_artifact", "low", "high", tuple(signals), "record as expected approximate-index behavior")
    if category == "resolved_by_exact":
        signals.append("exact or flat rerun resolves the mismatch")
        return FailureClassification("approximation_artifact", "low", "medium", tuple(signals), "retain trace but do not file as logic bug")
    if category == "manual_contract_review":
        signals.append("automated escalation could not establish a documented exception")
        return FailureClassification("needs_contract_review", "high", "medium", tuple(signals), "compare behavior against DBMS documentation")

    oracle = payload.get("oracle_decision")
    if isinstance(oracle, dict):
        status = str(oracle.get("status", ""))
        reason = str(oracle.get("reason", ""))
        if status == "mismatch":
            signals.append("metamorphic ranking violation")
            if reason:
                signals.append(reason)
            if _trace_has_stage(payload, "exact_or_flat", "passed"):
                signals.append("reproduces after exact or flat validation")
                return FailureClassification("confirmed_logic_bug", "critical", "high", tuple(signals), "reduce and generate bug report")
            return FailureClassification("candidate_logic_bug", "high", "medium", tuple(signals), "run inconsistency validation")
        if status == "invalid":
            signals.append("oracle rejected comparison preconditions")
            return FailureClassification("invalid_test_case", "low", "high", tuple(signals), "discard or regenerate seed")

    if payload.get("reduced_case"):
        signals.append("reduction preserved mismatch")
        return FailureClassification("reduced_reproducer", "critical", "high", tuple(signals), "file bug report")
    if payload.get("status") == "mismatch":
        signals.append("raw mismatch without validation trace")
        return FailureClassification("candidate_logic_bug", "high", "low", tuple(signals), "run Section 4.3 validation")

    signals.append("unrecognized artifact shape")
    return FailureClassification("unclassified", "medium", "low", tuple(signals), "inspect artifact manually")


def summarize_failures(payloads: Iterable[dict[str, object]]) -> FailureSummary:
    total = 0
    by_category: Counter[str] = Counter()
    by_severity: Counter[str] = Counter()
    by_target_metric: Counter[str] = Counter()
    next_actions: Counter[str] = Counter()
    for payload in payloads:
        total += 1
        classification = classify_failure(payload)
        by_category[classification.category] += 1
        by_severity[classification.severity] += 1
        next_actions[classification.next_action] += 1
        target = str(payload.get("target", "unknown"))
        metric = str(payload.get("metric", "unknown"))
        by_target_metric[f"{target}/{metric}"] += 1
    return FailureSummary(
        total=total,
        by_category=dict(sorted(by_category.items())),
        by_severity=dict(sorted(by_severity.items())),
        by_target_metric=dict(sorted(by_target_metric.items())),
        next_actions=dict(sorted(next_actions.items())),
    )


def classify_failure_file(input_file: Path, output_dir: Path) -> FailureSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = list(_read_jsonl(input_file))
    rows = []
    for payload in payloads:
        classification = classify_failure(payload)
        rows.append({**payload, "failure_classification": asdict(classification)})
    summary = summarize_failures(payloads)
    with (output_dir / "failure_classifications.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (output_dir / "failure_summary.json").write_text(json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n")
    return summary


def _trace_has_stage(payload: dict[str, object], stage: str, status: str) -> bool:
    trace = payload.get("trace", [])
    if not isinstance(trace, list):
        return False
    for item in trace:
        if isinstance(item, dict) and item.get("stage") == stage and item.get("status") == status:
            return True
    return False


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
