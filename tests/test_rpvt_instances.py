from vortex.rpvt.instances import instance_catalog_payload, spec_for, specs_for


def test_instance_catalog_expands_target_metric_specific_rpvt_instances():
    catalog = instance_catalog_payload()

    assert len(catalog) > 80
    assert any(item["target"] == "qdrant" and item["metric"] == "l2" for item in catalog)
    assert any("precision" in item["stress_tags"] for item in catalog)
    assert any("matrix_kernel" in item["stress_tags"] for item in catalog)


def test_spec_for_records_validity_conditions_and_parameter_domains():
    spec = spec_for("qdrant", "l2", "l2_householder")

    assert spec.family == "orthonormal"
    assert "norm_isometry" in spec.validity_conditions
    assert spec.parameter_domains["direction_strategy"] == ("seeded_sign_vector", "basis_difference")


def test_specs_for_respects_target_policy():
    names = [spec.construction for spec in specs_for("milvus", "ip")]

    assert "orthonormal_ip" in names
    assert "ip_scaled_orthonormal_embedding" in names
