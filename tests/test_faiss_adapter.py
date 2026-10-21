from vortex.faiss_adapter import FaissAdapter
from vortex.materialize import MaterializedSeed


def test_faiss_adapter_runs_l2_seed_locally():
    seed = MaterializedSeed(
        seed_id="faiss/l2/tiny/q000000/cfg000",
        target="faiss",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=2,
        query_vector=[0.0, 0.0],
        candidate_ids=[10, 20, 30],
        candidate_vectors=[[2.0, 0.0], [0.5, 0.0], [1.0, 0.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )

    result = FaissAdapter().run_seed(seed)

    assert result.ordered_ids == [20, 30]
    assert result.scores == [0.25, 1.0]


def test_faiss_adapter_runs_scalar_quantized_l2_seed_locally():
    seed = MaterializedSeed(
        seed_id="faiss/l2/tiny/q000000/cfg005",
        target="faiss",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=2,
        query_vector=[0.0, 0.0],
        candidate_ids=[10, 20, 30],
        candidate_vectors=[[2.0, 0.0], [0.5, 0.0], [1.0, 0.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "scalar", "params": {"bits": 8}},
    )

    result = FaissAdapter().run_seed(seed)

    assert result.ordered_ids == [20, 30]
