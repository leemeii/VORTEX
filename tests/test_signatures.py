from vortex.signatures import cluster_mismatch_payloads, signature_from_payload


def test_signature_classifies_order_change_and_component():
    payload = {
        "target": "qdrant",
        "metric": "l2",
        "rpvt": "affine_similarity",
        "original_ordered_ids": [1, 2],
        "mutant_ordered_ids": [2, 1],
        "index_config": {"kind": "hnsw"},
        "query_config": {"filter": None, "threshold": None},
        "quantization_config": {"kind": "none"},
    }

    signature = signature_from_payload(payload)

    assert signature.symptom == "order_change"
    assert signature.component == "indexing"


def test_cluster_mismatch_payloads_groups_duplicate_signatures():
    payload = {
        "seed_id": "a",
        "target": "faiss",
        "metric": "hamming",
        "rpvt": "bitwise_xor",
        "original_ordered_ids": [1, 2],
        "mutant_ordered_ids": [3, 4],
        "index_config": {"kind": "binary_hnsw"},
        "query_config": {},
        "quantization_config": {"kind": "none"},
    }
    duplicate = {**payload, "seed_id": "b"}

    clusters = cluster_mismatch_payloads([payload, duplicate])

    assert len(clusters) == 1
    assert clusters[0].count == 2
    assert clusters[0].seed_ids == ("a", "b")
