from vortex.api_validation import validate_seed_api_config, validate_seed_api_configs
from vortex.seeds import SeedRecord, iter_seed_records


def test_validate_seed_api_config_accepts_generated_seed():
    seed = next(iter_seed_records("qdrant", "l2", limit=1, configs_per_query=4))

    report = validate_seed_api_config(seed)

    assert report.valid is True
    assert report.errors == ()
    assert report.target == "qdrant"
    assert report.metric == "l2"


def test_validate_seed_api_config_rejects_unsupported_index_and_quantization():
    seed = SeedRecord(
        seed_id="milvus/hamming/tiny/q000000/cfg000",
        target="milvus",
        metric="hamming",
        dataset="tiny",
        query_index=0,
        config_index=0,
        vector_dimension=64,
        vector_representation="bit",
        top_k=5,
        candidate_sample={"strategy": "unit", "size": 100, "seed": 1},
        index_config={"kind": "ivf_pq", "params": {"nlist": 64, "m": 8}},
        query_config={"filter": {"field": "category", "op": "eq", "value": "bucket_1"}, "threshold": None, "search_params": {}},
        quantization_config={"kind": "product", "params": {"segments": 8}},
    )

    report = validate_seed_api_config(seed)

    assert report.valid is False
    assert any("unsupported index kind" in error for error in report.errors)
    assert any("unsupported quantization kind" in error for error in report.errors)


def test_validate_seed_api_configs_summarizes_error_categories():
    good = next(iter_seed_records("faiss", "l2", limit=1, configs_per_query=1))
    bad = SeedRecord(
        **{
            **good.__dict__,
            "seed_id": "faiss/l2/tiny/q000000/cfg999",
            "query_config": {**good.query_config, "filter": {"field": "category", "op": "eq", "value": "bucket_1"}},
        }
    )

    summary = validate_seed_api_configs([good, bad])

    assert summary.total == 2
    assert summary.valid == 1
    assert summary.invalid == 1
    assert summary.error_categories["unsupported query filter"] == 1
