from vortex.api_profiles import all_api_profiles, api_profiles_for


def test_api_profiles_cover_all_targets_with_executable_cases():
    profiles = all_api_profiles()
    targets = {profile.target for profile in profiles}

    assert targets == {"qdrant", "weaviate", "milvus", "faiss"}
    assert any(profile.executable for profile in profiles)
    assert len(profiles) > 500


def test_qdrant_profiles_include_quantized_search_controls():
    profiles = api_profiles_for("qdrant", "l2")

    assert any(profile.quantization_config["kind"] == "scalar" for profile in profiles)
    assert any(profile.quantization_config["params"].get("ignore") is True for profile in profiles)
    assert any(profile.query_config["search_params"].get("indexed_only") is True for profile in profiles)


def test_faiss_hamming_profiles_include_binary_index_family():
    profiles = api_profiles_for("faiss", "hamming")
    kinds = {profile.index_config["kind"] for profile in profiles}

    assert {"binary_flat", "binary_hnsw", "binary_ivf", "binary_hash", "binary_multihash"} <= kinds
