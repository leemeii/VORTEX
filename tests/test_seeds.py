import json

from vortex.seeds import iter_seed_records, seed_to_json


def test_seed_records_are_deterministic_and_reference_datasets():
    records = list(iter_seed_records("qdrant", "l2", limit=4))

    assert [record.dataset for record in records] == [
        "sift-128-euclidean",
        "sift-128-euclidean",
        "sift-128-euclidean",
        "sift-128-euclidean",
    ]
    assert records[0].seed_id == "qdrant/l2/sift-128-euclidean/q000000/cfg000"
    assert records[3].query_index == 3
    assert records[0].candidate_sample["seed"] == next(
        iter_seed_records("qdrant", "l2", limit=1)
    ).candidate_sample["seed"]
    assert records[0].candidate_sample["strategy"] == "deterministic_mixed_neighbors_random"
    assert records[0].candidate_sample["size"] > records[0].top_k


def test_seed_configs_are_deterministically_diverse():
    records = list(iter_seed_records("qdrant", "l2", limit=20))
    repeated = list(iter_seed_records("qdrant", "l2", limit=20))

    assert [seed_to_json(record) for record in records] == [seed_to_json(record) for record in repeated]
    assert len({record.top_k for record in records}) > 1
    assert len({record.index_config["kind"] for record in records}) > 1
    assert any(record.query_config["filter"] is not None for record in records)
    assert any(record.query_config["threshold"] is not None for record in records)
    assert len({record.quantization_config["kind"] for record in records}) > 1


def test_configs_per_query_systematically_covers_configuration_categories():
    records = list(iter_seed_records("milvus", "ip", limit=9, configs_per_query=9))

    assert {record.query_index for record in records} == {0}
    assert [record.config_index for record in records] == list(range(9))
    assert {"flat", "hnsw", "ivf_flat"} <= {record.index_config["kind"] for record in records}
    assert any(record.query_config["filter"] is not None for record in records)
    assert any(record.query_config["threshold"] is not None for record in records)
    assert {"none", "scalar", "product"} <= {record.quantization_config["kind"] for record in records}
    assert any(record.query_config["search_params"] for record in records)


def test_seed_records_mark_documented_capability_coverage():
    records = list(iter_seed_records("faiss", "hamming", limit=8, configs_per_query=8))

    assert any("binary" in record.index_config["covered_capabilities"] for record in records)
    assert any(record.index_config["kind"] == "binary_ivf" for record in records)
    assert any(record.index_config["kind"] == "binary_hash" for record in records)
    assert any(record.index_config["kind"] == "binary_multihash" for record in records)


def test_seed_json_is_compact_and_does_not_embed_vectors():
    record = next(iter_seed_records("milvus", "jaccard", limit=1))
    payload = json.loads(seed_to_json(record))

    assert payload["target"] == "milvus"
    assert payload["metric"] == "jaccard"
    assert payload["dataset"] == "kosarak-jaccard"
    assert "query_vector" not in payload
    assert "data_vectors" not in payload
    assert payload["vector_representation"] == "sparse_bit"
    assert payload["top_k"] in {1, 3, 5, 10, 20, 50}
