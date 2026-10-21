from vortex.target_capabilities import capabilities_for, capability_manifest, capability_names


def test_capability_catalog_covers_four_documented_targets():
    targets = {item["target"] for item in capability_manifest()}

    assert targets == {"qdrant", "weaviate", "milvus", "faiss"}


def test_qdrant_l2_capabilities_include_search_and_quantization_controls():
    names = capability_names("qdrant", "l2")

    assert "hnsw" in names
    assert "search_params" in names
    assert "score_threshold" in names
    assert "scalar" in names
    assert "product" in names
    assert "binary" in names


def test_faiss_hamming_capabilities_include_binary_index_family():
    capabilities = capabilities_for("faiss", "hamming")

    assert any(capability.name == "binary" for capability in capabilities)
    assert any("IndexBinaryHNSW" in capability.params for capability in capabilities)
