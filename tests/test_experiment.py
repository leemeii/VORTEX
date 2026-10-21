import json
from pathlib import Path

from vortex.experiment import summarize_experiment, write_experiment_summary


def test_summarize_experiment_aggregates_summaries_and_jsonl():
    root = Path("test_outputs/experiment/basic")
    artifact = root / "campaign" / "qdrant" / "l2"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "summary.json").write_text(json.dumps({"attempted": 2, "passed": 1, "mismatches": 1, "failed": 0}), encoding="utf-8")
    (artifact / "mismatches.jsonl").write_text(
        json.dumps(
            {
                "seed_id": "s",
                "target": "qdrant",
                "metric": "l2",
                "rpvt": "affine_similarity",
                "original_ordered_ids": [1, 2],
                "mutant_ordered_ids": [2, 1],
                "index_config": {"kind": "flat"},
                "query_config": {},
                "quantization_config": {"kind": "none"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    stats = summarize_experiment(root)

    assert stats.attempted == 2
    assert stats.mismatches == 1
    assert stats.signature_clusters == 1
    assert stats.by_target["qdrant"]["mismatches"] == 1


def test_write_experiment_summary_outputs_json_and_markdown():
    root = Path("test_outputs/experiment/write")
    artifact = root / "metamorphic" / "faiss" / "l2"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "summary.json").write_text(json.dumps({"attempted": 1, "passed": 1}), encoding="utf-8")

    stats = write_experiment_summary(root, root / "summary")

    assert stats.attempted == 1
    assert (root / "summary" / "experiment_summary.json").exists()
    assert (root / "summary" / "experiment_summary.md").exists()
