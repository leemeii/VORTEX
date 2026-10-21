import json
from pathlib import Path

from vortex.rpvt.artifacts import build_rpvt_artifact_bundle, write_rpvt_artifacts


def test_build_rpvt_artifact_bundle_contains_grid_and_validation_samples():
    bundle = build_rpvt_artifact_bundle("qdrant", "l2", limit_per_spec=2)

    assert bundle["target"] == "qdrant"
    assert bundle["metric"] == "l2"
    assert bundle["parameter_grid"]["summary"]["total"] > 10
    assert bundle["representative_points"]
    assert bundle["preservation"]["summary"]["checked"] >= 1


def test_write_rpvt_artifacts_outputs_json_files():
    output = Path("test_outputs/rpvt_artifacts/basic")

    bundle = write_rpvt_artifacts(output, target="faiss", metric="hamming", limit_per_spec=2)

    assert (output / "rpvt_artifacts.json").exists()
    assert (output / "rpvt_parameter_grid.jsonl").exists()
    payload = json.loads((output / "rpvt_artifacts.json").read_text(encoding="utf-8"))
    assert payload["target"] == "faiss"
    assert bundle["metric"] == "hamming"
