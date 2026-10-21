import json
from pathlib import Path

from vortex.coverage import summarize_artifact_coverage, summarize_seed_coverage, write_coverage_report
from vortex.seeds import iter_seed_records


def test_summarize_seed_coverage_counts_capabilities():
    records = list(iter_seed_records("qdrant", "l2", limit=10, configs_per_query=10))

    summary = summarize_seed_coverage(records, rpvt_constructions=("affine_similarity", "l2_householder"))

    assert summary.seeds == 10
    assert summary.targets["qdrant"] == 10
    assert "flat" in summary.index_kinds
    assert summary.rpvt_constructions["affine_similarity"] == 1
    assert any(name.startswith("qdrant/") for name in summary.capabilities)


def test_write_coverage_report_writes_summary_and_catalog():
    output = Path("test_outputs/coverage/basic")
    records = list(iter_seed_records("faiss", "hamming", limit=3))
    summary = summarize_seed_coverage(records)

    write_coverage_report(summary, output)

    assert json.loads((output / "coverage_summary.json").read_text(encoding="utf-8"))["seeds"] == 3
    assert json.loads((output / "capability_catalog.json").read_text(encoding="utf-8"))


def test_summarize_artifact_coverage_reads_rpvt_payloads():
    output = Path("test_outputs/coverage/artifact")
    output.mkdir(parents=True, exist_ok=True)
    (output / "mismatches.jsonl").write_text(
        json.dumps({"seed_id": "s", "target": "qdrant", "metric": "l2", "rpvt": "affine_similarity"}) + "\n",
        encoding="utf-8",
    )

    summary = summarize_artifact_coverage(output)

    assert summary.seeds == 1
    assert summary.rpvt_constructions["affine_similarity"] == 1
