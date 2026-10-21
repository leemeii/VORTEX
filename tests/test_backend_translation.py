from vortex.backend_translation import translate_faiss, translate_milvus, translate_qdrant, translate_seed, translate_weaviate
from vortex.materialize import MaterializedSeed


def test_translate_qdrant_includes_quantized_search_params():
    seed = _seed("qdrant", "l2")
    seed = seed.__class__(
        **{
            **seed.__dict__,
            "quantization_config": {"kind": "scalar", "params": {"always_ram": True, "ignore": True, "rescore": False}},
            "query_config": {**seed.query_config, "search_params": {"exact": False, "indexed_only": True}},
        }
    )

    translated = translate_qdrant(seed)

    assert translated.collection_config["quantization_config"]["scalar"]["always_ram"] is True
    assert translated.query_config["search_params"]["indexed_only"] is True
    assert translated.query_config["search_params"]["quantization"]["ignore"] is True


def test_translate_weaviate_dynamic_index_and_rq():
    seed = _seed("weaviate", "cosine")
    seed = seed.__class__(
        **{
            **seed.__dict__,
            "index_config": {"kind": "dynamic", "params": {"threshold": 50000}},
            "quantization_config": {"kind": "rq", "params": {"bits": 8, "rescore_limit": 100}},
        }
    )

    translated = translate_weaviate(seed)

    assert translated.collection_config["vectorIndexType"] == "dynamic"
    assert translated.collection_config["vectorIndexConfig"]["rq"]["enabled"] is True


def test_translate_milvus_product_quantization_to_ivf_pq():
    seed = _seed("milvus", "ip")
    seed = seed.__class__(**{**seed.__dict__, "quantization_config": {"kind": "product", "params": {"segments": 2, "nbits": 4}}})

    translated = translate_milvus(seed)

    assert translated.index_config["index_type"] == "IVF_PQ"
    assert translated.index_config["params"]["m"] == 2


def test_translate_faiss_lsh_and_training_flag():
    seed = _seed("faiss", "l2")
    seed = seed.__class__(**{**seed.__dict__, "index_config": {"kind": "lsh", "params": {"nbits": 64}}})

    translated = translate_faiss(seed)

    assert translated.index_config["factory"] == "IndexLSH"
    assert translated.index_config["requires_training"] is False
    assert translate_seed(seed).target == "faiss"


def _seed(target, metric):
    return MaterializedSeed(
        seed_id=f"{target}/{metric}/tiny/q000000/cfg000",
        target=target,
        metric=metric,
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=4,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        candidate_ids=[1, 2, 3],
        candidate_vectors=[[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )
