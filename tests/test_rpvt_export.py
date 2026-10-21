import json
from pathlib import Path

from vortex.rpvt.export import build_rpvt_export, write_rpvt_export


def test_build_rpvt_export_combines_policy_runbook_and_theory():
    export = build_rpvt_export("qdrant", "l2", limit_per_spec=2)

    assert export["target"] == "qdrant"
    assert export["metric"] == "l2"
    assert export["runbook"]["total_instances"] >= 1
    assert export["theory"]["summary"]["passed"] >= 1
    assert export["policies"]


def test_write_rpvt_export_outputs_bundle_and_split_files():
    output = Path("test_outputs/rpvt_export/basic")

    export = write_rpvt_export(output, "weaviate", "cosine", limit_per_spec=2)

    assert export["metric"] == "cosine"
    assert json.loads((output / "rpvt_export.json").read_text(encoding="utf-8"))
    assert (output / "rpvt_policies.jsonl").exists()
    assert (output / "rpvt_theory.jsonl").exists()
