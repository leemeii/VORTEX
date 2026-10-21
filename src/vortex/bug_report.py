from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BugReport:
    issue_title: str
    target: str
    metric: str
    seed_id: str
    rpvt: str
    classification: str
    markdown: str
    payload: dict[str, object]


def build_bug_report(review_payload: dict[str, object]) -> BugReport:
    target = str(review_payload.get("target", "unknown"))
    metric = str(review_payload.get("metric", "unknown"))
    seed_id = str(review_payload.get("seed_id", "unknown"))
    rpvt = str(review_payload.get("rpvt", "unknown"))
    classification = str(review_payload.get("classification", "needs_manual_documented_contract_review"))
    title = f"[VORTEX] {target} {metric} ranking changes after {rpvt}"
    markdown = _markdown_report(title, review_payload)
    return BugReport(
        issue_title=title,
        target=target,
        metric=metric,
        seed_id=seed_id,
        rpvt=rpvt,
        classification=classification,
        markdown=markdown,
        payload=review_payload,
    )


def write_bug_reports(review_file: Path, output_dir: Path, limit: int | None = None) -> list[BugReport]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    with review_file.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            if not line.strip():
                continue
            report = build_bug_report(json.loads(line))
            reports.append(report)
            stem = _safe_stem(report.seed_id, index)
            (output_dir / f"{stem}.json").write_text(
                json.dumps(_report_payload(report), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            (output_dir / f"{stem}.md").write_text(report.markdown, encoding="utf-8")
    summary = {
        "reports": len(reports),
        "targets": sorted({report.target for report in reports}),
        "metrics": sorted({report.metric for report in reports}),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return reports


def _markdown_report(title: str, payload: dict[str, object]) -> str:
    trace = payload.get("trace")
    trace_rows = _trace_table(trace if isinstance(trace, list) else [])
    return "\n".join(
        [
            f"# {title}",
            "",
            "## Summary",
            "",
            "A ranking-preserving vector transformation changed the ordered Top-k identifiers.",
            "This report is generated after the Section 4.3 escalation workflow and still requires documented-contract review.",
            "",
            "## Case",
            "",
            f"- Target: `{payload.get('target', 'unknown')}`",
            f"- Metric: `{payload.get('metric', 'unknown')}`",
            f"- Seed: `{payload.get('seed_id', 'unknown')}`",
            f"- RPVT: `{payload.get('rpvt', 'unknown')}`",
            f"- Classification: `{payload.get('classification', 'unknown')}`",
            "",
            "## Validation Trace",
            "",
            trace_rows,
            "",
            "## Contract Review Checklist",
            "",
            "- Metric semantics match the documented distance or similarity definition.",
            "- Index type and search parameters are documented as exact or approximate.",
            "- Quantization behavior is documented, including rescoring and oversampling.",
            "- Score threshold and result-ordering behavior are documented for ties and precision.",
            "- Vector type and precision are documented for the tested path.",
            "- The RPVT validity checks all pass.",
            "",
            "## Raw Payload",
            "",
            "```json",
            json.dumps(payload, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )


def _trace_table(trace: list[dict[str, object]]) -> str:
    if not trace:
        return "No validation trace was recorded."
    rows = ["| Level | Passed | Original IDs | Mutant IDs |", "| --- | --- | --- | --- |"]
    for item in trace:
        rows.append(
            "| "
            + " | ".join(
                [
                    str(item.get("level", "unknown")),
                    str(item.get("passed", "unknown")),
                    "`" + json.dumps(item.get("original_ordered_ids", [])) + "`",
                    "`" + json.dumps(item.get("mutant_ordered_ids", [])) + "`",
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def _safe_stem(seed_id: str, index: int) -> str:
    safe = "".join(char if char.isalnum() else "_" for char in seed_id).strip("_")
    return f"{index:05d}_{safe[:120]}"


def _report_payload(report: BugReport) -> dict[str, object]:
    return {
        "issue_title": report.issue_title,
        "target": report.target,
        "metric": report.metric,
        "seed_id": report.seed_id,
        "rpvt": report.rpvt,
        "classification": report.classification,
        "payload": report.payload,
    }
