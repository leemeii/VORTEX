from pathlib import Path

from vortex.rpvt.instance_runner import build_instance_runbook, write_instance_runbook


def test_build_instance_runbook_includes_policy_and_parameter_points():
    runbook = build_instance_runbook("milvus", "ip", limit_per_spec=2)

    assert runbook.target == "milvus"
    assert runbook.metric == "ip"
    assert runbook.instances
    assert all(instance.policy_priority >= 0 for instance in runbook.instances)
    assert any("exact_search" in instance.escalation_modes for instance in runbook.instances)


def test_write_instance_runbook_outputs_json_and_markdown():
    output = Path("test_outputs/rpvt_runbook/basic")

    runbook = write_instance_runbook(output, "faiss", "hamming", limit_per_spec=2)

    assert runbook.instances
    assert (output / "rpvt_runbook.json").exists()
    assert "RPVT Instance Runbook" in (output / "rpvt_runbook.md").read_text(encoding="utf-8")
