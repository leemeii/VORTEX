from vortex.materialize import MaterializedSeed
from vortex.milvus_adapter import MilvusAdapter, MilvusConnectionConfig, _alias, _collection_name, _index_params, _index_type, _search_params


def test_milvus_metric_mapping_for_dense_metrics():
    adapter = MilvusAdapter(MilvusConnectionConfig(host="localhost", port=19530))

    assert adapter.validate_metric("l2") == "L2"
    assert adapter.validate_metric("cosine") == "COSINE"
    assert adapter.validate_metric("ip") == "IP"


def test_milvus_quantization_maps_to_real_index_types_and_params():
    scalar_seed = _seed({"kind": "scalar", "params": {"bits": 8}}, candidate_count=50)
    product_seed = _seed({"kind": "product", "params": {"segments": 2, "nbits": 4}}, candidate_count=200)

    assert _index_type(scalar_seed, binary=False) == "IVF_SQ8"
    assert _index_params(scalar_seed)["nlist"] == 50
    assert _search_params(scalar_seed)["nprobe"] == 8

    assert _index_type(product_seed, binary=False) == "IVF_PQ"
    assert _index_params(product_seed) == {"nlist": 128, "m": 2, "nbits": 4}
    assert _search_params(product_seed)["nprobe"] == 8


def test_milvus_collection_and_alias_use_execution_token_to_avoid_parallel_collisions():
    first_collection = _collection_name("milvus/l2/tiny/q000000/cfg000", "run-a")
    second_collection = _collection_name("milvus/l2/tiny/q000000/cfg000", "run-b")
    first_alias = _alias("milvus/l2/tiny/q000000/cfg000", "run-a")
    second_alias = _alias("milvus/l2/tiny/q000000/cfg000", "run-b")

    assert first_collection != second_collection
    assert first_alias != second_alias
    assert first_collection.startswith("vortex_")
    assert first_alias.startswith("vortex_")


def _seed(quantization_config, candidate_count):
    return MaterializedSeed(
        seed_id="milvus/l2/tiny/q000000/cfg000",
        target="milvus",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=4,
        query_vector=[0.0, 0.0, 0.0, 0.0],
        candidate_ids=list(range(candidate_count)),
        candidate_vectors=[[float(index), 0.0, 0.0, 0.0] for index in range(candidate_count)],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config=quantization_config,
    )
