from vortex.rpvt.policy import policy_for, ranked_policies, select_policy_constructions


def test_policy_for_records_target_metric_rationale():
    policy = policy_for("qdrant", "l2", "affine_zero_padding")

    assert policy.enabled is True
    assert policy.priority >= 80
    assert "dimension" in " ".join(policy.rationale).lower()
    assert "exact_search" in policy.escalation_modes


def test_ranked_policies_include_disabled_reasons_for_unsupported_metric():
    policies = ranked_policies("faiss", "jaccard")

    assert policies
    assert all(policy.metric == "jaccard" for policy in policies)
    assert any(policy.enabled for policy in policies)


def test_select_policy_constructions_prefers_enabled_high_priority_items():
    selected = select_policy_constructions("weaviate", "cosine", limit=4)

    assert len(selected) == 4
    assert selected[0] in {"cosine_query_scale", "cosine_per_data_scale", "cosine_scaled_embedding"}
