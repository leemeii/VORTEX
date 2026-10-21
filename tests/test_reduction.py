from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.reduction import reduce_mismatch_case


class AlwaysMismatchAdapter:
    def run_seed(self, seed):
        if "/mutant/" in seed.seed_id:
            return QdrantSearchResult([2, 1], [1.0, 0.5], {})
        return QdrantSearchResult([1, 2], [1.0, 0.5], {})


def test_reduce_mismatch_case_preserves_trigger_while_simplifying():
    seed = MaterializedSeed(
        seed_id="qdrant/l2/tiny/q000000/cfg000",
        target="qdrant",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=4,
        vector_dimension=6,
        query_vector=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        candidate_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        candidate_vectors=[[float(index), 0.0, 0.0, 0.0, 0.0, 0.0] for index in range(8)],
        index_config={"kind": "hnsw", "params": {"m": 16}},
        query_config={
            "filter": {"field": "category", "op": "eq", "value": "bucket_0"},
            "threshold": {"direction": "max_distance", "value": 10.0},
            "search_params": {"hnsw_ef": 16},
            "returned_fields": ["id"],
        },
        quantization_config={"kind": "scalar", "params": {"bits": 8}},
        candidate_payloads=[{"category": "bucket_0"} for _ in range(8)],
    )

    result = reduce_mismatch_case(seed, AlwaysMismatchAdapter())

    assert result.preserved_mismatch is True
    assert result.reduced_candidate_count <= result.original_candidate_count
    assert result.reduced_dimension <= result.original_dimension
    assert any(step.accepted for step in result.steps)
