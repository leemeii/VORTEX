from vortex.materialize import MaterializedSeed
from vortex.seed_filter import validate_materialized_seed


def test_seed_filter_accepts_unique_top_k_plus_boundary():
    seed = _seed([[0.0], [1.0], [3.0]], top_k=2)

    result = validate_materialized_seed(seed)

    assert result.valid is True
    assert result.reason == "valid"
    assert result.ordered_ids == [1, 2, 3]


def test_seed_filter_rejects_tie_inside_top_k():
    seed = _seed([[1.0], [-1.0], [3.0]], top_k=2)

    result = validate_materialized_seed(seed)

    assert result.valid is False
    assert result.reason == "top_k_tie"


def test_seed_filter_rejects_tie_at_top_k_boundary():
    seed = _seed([[0.0], [1.0], [-1.0]], top_k=2)

    result = validate_materialized_seed(seed)

    assert result.valid is False
    assert result.reason == "top_k_boundary_tie"


def test_seed_filter_rejects_zero_cosine_query():
    seed = _seed([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], metric="cosine", query=[0.0, 0.0])

    result = validate_materialized_seed(seed)

    assert result.valid is False
    assert result.reason == "invalid_metric_domain"


def _seed(vectors, metric="l2", query=None, top_k=2):
    return MaterializedSeed(
        seed_id="qdrant/l2/tiny/q000000/cfg000",
        target="qdrant",
        metric=metric,
        dataset="tiny",
        query_index=0,
        top_k=top_k,
        vector_dimension=len(vectors[0]),
        query_vector=query or [0.0] * len(vectors[0]),
        candidate_ids=[index + 1 for index in range(len(vectors))],
        candidate_vectors=vectors,
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )
