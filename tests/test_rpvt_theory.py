from vortex.rpvt.theory import audit_construction_theory, audit_metric_theory


def test_audit_construction_theory_reports_required_proof_fields():
    audit = audit_construction_theory("l2", "l2_rotation_2d")

    assert audit.metric == "l2"
    assert audit.construction == "l2_rotation_2d"
    assert audit.status == "pass"
    assert audit.obligations


def test_audit_metric_theory_covers_registered_metric_variants():
    audits = audit_metric_theory("cosine")

    assert audits
    assert all(audit.metric == "cosine" for audit in audits)
    assert all(audit.status == "pass" for audit in audits)
