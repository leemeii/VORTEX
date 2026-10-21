import json
from pathlib import Path

from vortex.bug_report import build_bug_report, write_bug_reports


def test_build_bug_report_includes_contract_review_checklist():
    report = build_bug_report(_payload())

    assert report.issue_title == "[VORTEX] qdrant l2 ranking changes after affine_similarity"
    assert "Contract Review Checklist" in report.markdown
    assert "exact_or_flat" in report.markdown


def test_write_bug_reports_outputs_json_markdown_and_summary():
    root = Path("test_outputs/bug_report/basic")
    root.mkdir(parents=True, exist_ok=True)
    review_file = root / "manual_contract_review.jsonl"
    review_file.write_text(json.dumps(_payload()) + "\n", encoding="utf-8")

    reports = write_bug_reports(review_file, root / "reports")

    assert len(reports) == 1
    assert (root / "reports" / "summary.json").exists()
    assert list((root / "reports").glob("*.md"))


def _payload():
    return {
        "seed_id": "qdrant/l2/tiny/q000000/cfg000",
        "target": "qdrant",
        "metric": "l2",
        "rpvt": "affine_similarity",
        "classification": "needs_manual_documented_contract_review",
        "trace": [
            {
                "level": "exact_or_flat",
                "passed": False,
                "original_ordered_ids": [1, 2],
                "mutant_ordered_ids": [2, 1],
            }
        ],
    }
