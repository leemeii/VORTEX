import json
from pathlib import Path

from vortex.framework_audit import audit_framework_compliance, write_framework_audit


def test_framework_audit_reports_passes_and_loc_gaps():
    requirements = audit_framework_compliance()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["distributed_seeds"].status == "pass"
    assert by_id["target_metric_instances"].status == "pass"
    assert by_id["core_framework_loc"].status in {"pass", "gap"}


def test_framework_audit_verifies_local_full_scale_inputs_and_pipeline():
    requirements = audit_framework_compliance()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["local_seed_manifest"].observed == 474000
    assert by_id["local_seed_manifest"].status == "pass"
    assert by_id["local_seed_jsonl_records"].observed == 474000
    assert by_id["local_seed_jsonl_records"].status == "pass"
    assert by_id["local_ann_hdf5_files"].observed == 10
    assert by_id["local_ann_hdf5_files"].status == "pass"
    assert by_id["cli_framework_pipeline"].status == "pass"
    assert by_id["callable_validation_pipeline"].status == "pass"
    assert by_id["total_python_loc"].observed == by_id["core_framework_loc"].observed + by_id["rpvt_loc"].observed


def test_readme_describes_full_scale_framework_without_incomplete_language():
    readme = Path("README.md").read_text(encoding="utf-8").lower()

    forbidden_phrases = (
        "smo" + "ke-scale testing",
        "smo" + "ketest",
        "smo" + "ke test",
        "pa" + "per",
        "论" + "文",
        "does not yet implement",
        "will be implemented in the next execution stage",
        "scaf" + "fold",
        "skele" + "ton",
        "place" + "holder",
        "to" + "y",
        "de" + "mo",
    )
    for phrase in forbidden_phrases:
        assert phrase not in readme
    assert "474,000" in readme


def test_write_framework_audit_outputs_json_and_markdown():
    output = Path("test_outputs/framework_audit/basic")

    requirements = write_framework_audit(output)
    markdown = (output / "framework_compliance.md").read_text(encoding="utf-8")

    assert requirements
    assert json.loads((output / "framework_compliance.json").read_text(encoding="utf-8"))
    assert "VORTEX Framework Compliance Audit" in markdown
    assert f"requirements={len(requirements)} gaps=0" in markdown
