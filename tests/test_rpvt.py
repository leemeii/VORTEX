from vortex.materialize import MaterializedSeed
from vortex.metrics import ranking_key
from vortex.rpvt import apply_rpvt, apply_rpvt_instance, rpvt_registry, rpvt_variants


def test_rpvt_registry_contains_20_target_metric_instances():
    registry = rpvt_registry()

    assert len(registry) == 20
    assert ("qdrant", "l2") in registry
    assert ("weaviate", "hamming") in registry
    assert ("milvus", "jaccard") in registry
    assert ("faiss", "jaccard") in registry


def test_rpvt_variants_expose_multiple_constructions_per_metric():
    assert rpvt_variants("l2")[:2] == ("affine_similarity", "affine_scale_translate")
    assert rpvt_variants("ip")[:2] == ("orthonormal_ip", "orthonormal_ip_query_scale")
    assert rpvt_variants("cosine")[:2] == ("orthonormal_cosine", "cosine_global_rescale")
    assert rpvt_variants("hamming")[:2] == ("bitwise_xor", "bitwise_xor_block")
    assert rpvt_variants("jaccard")[:2] == ("set_relabeling", "set_reverse_relabeling")
    assert len(rpvt_variants("l2")) >= 7
    assert len(rpvt_variants("cosine")) >= 6


def test_target_specific_policy_prioritizes_known_stress_instances():
    assert rpvt_variants("l2", target="qdrant")[:3] == (
        "affine_similarity",
        "affine_zero_padding",
        "affine_constant_padding",
    )
    assert "orthonormal_ip_sign_flip" in rpvt_variants("ip", target="milvus")
    assert "cosine_sign_flip" in rpvt_variants("cosine", target="weaviate")


def test_rpvt_instance_records_parameters_validity_and_key_map():
    seed = _dense_seed("qdrant", "l2")

    result = apply_rpvt_instance(seed, construction="affine_positive_scale")

    assert result.mutant.seed_id.endswith("/mutant/affine_positive_scale")
    assert result.params["scale"] > 0.0
    assert result.key_map.startswith("z ->")
    assert all(item.passed for item in result.validity_checks)
    assert {item.condition for item in result.validity_checks} == {"positive_scale"}


def test_l2_affine_zero_padding_preserves_ids_and_changes_dimension():
    seed = _dense_seed("qdrant", "l2")

    mutant = apply_rpvt(seed)

    assert mutant.seed_id.endswith("/mutant/affine_similarity")
    assert mutant.candidate_ids == seed.candidate_ids
    assert mutant.vector_dimension == seed.vector_dimension + 3
    assert mutant.query_vector[-3:] == [0.5, 0.5, 0.5]
    assert mutant.candidate_vectors[0][-3:] == [0.5, 0.5, 0.5]


def test_l2_alternate_affine_variant_keeps_dimension_and_translates():
    seed = _dense_seed("qdrant", "l2")

    mutant = apply_rpvt(seed, construction="affine_scale_translate")

    assert mutant.seed_id.endswith("/mutant/affine_scale_translate")
    assert mutant.vector_dimension == seed.vector_dimension
    assert mutant.query_vector == [1.75, 2.75]
    assert mutant.candidate_vectors[0] == [2.5, -0.25]


def test_ip_scaling_preserves_ids_and_uses_positive_shared_scale():
    seed = _dense_seed("milvus", "ip")

    mutant = apply_rpvt(seed)

    assert mutant.candidate_ids == seed.candidate_ids
    assert mutant.query_vector == [2.0, 4.0, 0.0, 0.0, 0.0]
    assert mutant.candidate_vectors[0] == [3.0, 0.0, 0.0, 0.0, 0.0]


def test_ip_alternate_query_scale_variant():
    seed = _dense_seed("milvus", "ip")

    mutant = apply_rpvt(seed, construction="orthonormal_ip_query_scale")

    assert mutant.query_vector == [0.5, 1.0]
    assert mutant.candidate_vectors == seed.candidate_vectors


def test_cosine_per_id_scaling_preserves_ids():
    seed = _dense_seed("weaviate", "cosine")

    mutant = apply_rpvt(seed)

    assert mutant.candidate_ids == seed.candidate_ids
    assert mutant.query_vector == [2.0, 4.0, 0.0, 0.0, 0.0]
    assert mutant.candidate_vectors[0] == [3.0, 0.0, 0.0, 0.0, 0.0]
    assert mutant.candidate_vectors[1] == [0.0, 3.0, 0.0, 0.0, 0.0]


def test_cosine_alternate_global_rescale_variant():
    seed = _dense_seed("weaviate", "cosine")

    mutant = apply_rpvt(seed, construction="cosine_global_rescale")

    assert mutant.query_vector == [0.75, 1.5]
    assert mutant.candidate_vectors[0] == [4.5, 0.0]


def test_hamming_xor_translation_preserves_ids_and_flips_bits():
    seed = MaterializedSeed(
        seed_id="faiss/hamming/tiny/q000000/cfg000",
        target="faiss",
        metric="hamming",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=4,
        query_vector=[1, 0, 1, 0],
        candidate_ids=[1, 2],
        candidate_vectors=[[1, 0, 0, 0], [0, 1, 1, 1]],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )

    mutant = apply_rpvt(seed)

    assert mutant.candidate_ids == [1, 2]
    assert mutant.query_vector == [0, 0, 0, 0]
    assert mutant.candidate_vectors == [[0, 0, 1, 0], [1, 1, 0, 1]]


def test_hamming_alternate_block_xor_variant():
    seed = MaterializedSeed(
        seed_id="faiss/hamming/tiny/q000000/cfg000",
        target="faiss",
        metric="hamming",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=4,
        query_vector=[1, 0, 1, 0],
        candidate_ids=[1, 2],
        candidate_vectors=[[1, 0, 0, 0], [0, 1, 1, 1]],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )

    mutant = apply_rpvt(seed, construction="bitwise_xor_block")

    assert mutant.query_vector == [0, 1, 0, 1]
    assert mutant.candidate_vectors == [[0, 1, 1, 1], [1, 0, 0, 0]]


def test_jaccard_relabeling_preserves_ids_and_relabels_sets():
    seed = MaterializedSeed(
        seed_id="faiss/jaccard/tiny/q000000/cfg000",
        target="faiss",
        metric="jaccard",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=5,
        query_vector=[0, 2],
        candidate_ids=[1, 2],
        candidate_vectors=[[0, 2, 4], [1, 3]],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )

    mutant = apply_rpvt(seed)

    assert mutant.candidate_ids == [1, 2]
    assert mutant.query_vector == [1, 3]
    assert mutant.candidate_vectors == [[1, 3, 0], [2, 4]]


def test_jaccard_alternate_reverse_relabeling_variant():
    seed = MaterializedSeed(
        seed_id="faiss/jaccard/tiny/q000000/cfg000",
        target="faiss",
        metric="jaccard",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=5,
        query_vector=[0, 2],
        candidate_ids=[1, 2],
        candidate_vectors=[[0, 2, 4], [1, 3]],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )

    mutant = apply_rpvt(seed, construction="set_reverse_relabeling")

    assert mutant.query_vector == [4, 2]
    assert mutant.candidate_vectors == [[4, 2, 0], [3, 1]]


def test_all_rpvt_variants_preserve_ranking_order_for_representative_seeds():
    seeds = [
        _dense_seed("qdrant", "l1"),
        _dense_seed("qdrant", "l2"),
        _dense_seed("milvus", "ip"),
        _dense_seed("weaviate", "cosine"),
        _hamming_seed(),
        _jaccard_seed(),
    ]

    for seed in seeds:
        original = _ordered_ids(seed)
        for construction in rpvt_variants(seed.metric):
            mutant = apply_rpvt(seed, construction=construction)
            assert _ordered_ids(mutant) == original, construction


def _dense_seed(target: str, metric: str) -> MaterializedSeed:
    return MaterializedSeed(
        seed_id=f"{target}/{metric}/tiny/q000000/cfg000",
        target=target,
        metric=metric,
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=2,
        query_vector=[1.0, 2.0],
        candidate_ids=[10, 20],
        candidate_vectors=[[1.5, 0.0], [0.0, 1.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )


def _hamming_seed() -> MaterializedSeed:
    return MaterializedSeed(
        seed_id="faiss/hamming/tiny/q000000/cfg000",
        target="faiss",
        metric="hamming",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=8,
        query_vector=[1, 0, 1, 0, 1, 0, 1, 0],
        candidate_ids=[1, 2, 3],
        candidate_vectors=[
            [1, 0, 1, 0, 0, 0, 1, 0],
            [1, 1, 1, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )


def _jaccard_seed() -> MaterializedSeed:
    return MaterializedSeed(
        seed_id="faiss/jaccard/tiny/q000000/cfg000",
        target="faiss",
        metric="jaccard",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=11,
        query_vector=[0, 2, 5],
        candidate_ids=[1, 2, 3],
        candidate_vectors=[[0, 2, 5, 8], [0, 2], [1, 3, 7]],
        index_config={"kind": "binary_flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )


def _ordered_ids(seed: MaterializedSeed) -> list[int]:
    rows = [
        (ranking_key(seed.metric, seed.query_vector, vector), candidate_id)
        for candidate_id, vector in zip(seed.candidate_ids, seed.candidate_vectors)
    ]
    rows.sort(key=lambda item: (-item[0], item[1]))
    return [candidate_id for _, candidate_id in rows]
