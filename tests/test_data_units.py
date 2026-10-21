from vortex.data_units import data_unit_profiles, datasets_reused_for_l1, profiles_for_metric, sampling_plan


def test_data_unit_profiles_include_l1_reuse_and_all_metric_domains():
    profiles = data_unit_profiles()
    metrics = {profile.metric for profile in profiles}

    assert {"l1", "l2", "cosine", "ip", "hamming", "jaccard"} <= metrics
    assert set(datasets_reused_for_l1()) == {profile.dataset for profile in profiles_for_metric("l1")}
    assert len(profiles_for_metric("l1")) == 3


def test_data_unit_profiles_record_metric_domain_constraints():
    cosine = profiles_for_metric("cosine")[0]
    hamming = profiles_for_metric("hamming")[0]
    jaccard = profiles_for_metric("jaccard")[0]

    assert "nonzero_query" in cosine.domain_constraints
    assert "equal_bit_length" in hamming.domain_constraints
    assert "nonempty_union" in jaccard.domain_constraints


def test_sampling_plan_uses_neighbors_then_random_fill():
    plan = sampling_plan("l2", candidate_count=1000, top_k=10)

    assert plan.strategy == "deterministic_mixed_neighbors_random"
    assert plan.neighbor_prefix == 100
    assert plan.random_fill == 900
    assert plan.min_candidates == 11
