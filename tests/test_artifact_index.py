import json
from pathlib import Path

from vortex.artifact_index import index_artifacts, write_artifact_index


def test_index_artifacts_counts_jsonl_status_fields():
    root = Path("test_outputs/artifact_index/basic")
    root.mkdir(parents=True, exist_ok=True)
    (root / "mismatches.jsonl").write_text(
        json.dumps({"target": "qdrant", "metric": "l2", "status": "mismatch"}) + "\n"
        + json.dumps({"target": "qdrant", "metric": "l2", "status": "passed"}) + "\n",
        encoding="utf-8",
    )

    index = index_artifacts(root)

    assert index.files == 1
    assert index.records == 2
    assert index.by_status["mismatch"] == 1


def test_index_artifacts_infers_status_from_result_filename():
    root = Path("test_outputs/artifact_index/inferred")
    artifact = root / "faiss" / "l2"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "passed.jsonl").write_text(json.dumps({"target": "faiss", "metric": "l2"}) + "\n", encoding="utf-8")
    (artifact / "validated.jsonl").write_text(json.dumps({"target": "faiss", "metric": "l2"}) + "\n", encoding="utf-8")

    index = index_artifacts(root)

    assert index.by_status["passed"] == 1
    assert index.by_status["validated"] == 1


def test_index_artifacts_infers_api_validation_status_from_valid_field():
    root = Path("test_outputs/artifact_index/api_validation")
    root.mkdir(parents=True, exist_ok=True)
    (root / "api_validation_reports.jsonl").write_text(
        json.dumps({"target": "faiss", "metric": "l2", "valid": True}) + "\n"
        + json.dumps({"target": "faiss", "metric": "l2", "valid": False}) + "\n",
        encoding="utf-8",
    )

    index = index_artifacts(root)

    assert index.by_status["valid"] == 1
    assert index.by_status["invalid"] == 1
    assert index.by_category["api_validation"] == 2


def test_write_artifact_index_outputs_json_and_markdown():
    root = Path("test_outputs/artifact_index/write")
    root.mkdir(parents=True, exist_ok=True)
    (root / "results.jsonl").write_text(json.dumps({"target": "faiss", "metric": "ip", "category": "confirmed_logic_bug"}) + "\n")

    index = write_artifact_index(root, root / "index")

    assert index.records == 1
    assert (root / "index" / "artifact_index.json").exists()
    assert "Artifact Index" in (root / "index" / "artifact_index.md").read_text(encoding="utf-8")
