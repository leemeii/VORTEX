from __future__ import annotations
from dataclasses import dataclass
from vortex.materialize import MaterializedSeed
@dataclass(frozen=True)
class TranslationResult:
    target: str
    metric: str
    collection_config: dict[str, object]
    index_config: dict[str, object]
    query_config: dict[str, object]
    quantization_config: dict[str, object]
    warnings: tuple[str, ...]
def translate_seed(seed: MaterializedSeed) -> TranslationResult:
    if seed.target == "qdrant":
        return translate_qdrant(seed)
    if seed.target == "weaviate":
        return translate_weaviate(seed)
    if seed.target == "milvus":
        return translate_milvus(seed)
    if seed.target == "faiss":
        return translate_faiss(seed)
    raise ValueError(f"unsupported target: {seed.target}")
def translate_qdrant(seed: MaterializedSeed) -> TranslationResult:
    warnings = []
    collection = {
        "vectors_config": {
            "size": seed.vector_dimension,
            "distance": _qdrant_distance(seed.metric),
            "on_disk": bool(seed.index_config.get("params", {}).get("on_disk", False)),
        }
    }
    if seed.index_config.get("kind") == "hnsw":
        collection["hnsw_config"] = {
            "m": int(seed.index_config.get("params", {}).get("m", 16)),
            "ef_construct": int(seed.index_config.get("params", {}).get("ef_construct", 100)),
        }
    quantization = _qdrant_quantization(seed)
    if quantization:
        collection["quantization_config"] = quantization
    query = {
        "limit": seed.top_k,
        "filter": _logical_filter(seed),
        "score_threshold": _threshold_value(seed),
        "search_params": _qdrant_search_params(seed),
        "with_payload": "metadata" in seed.query_config.get("returned_fields", []),
        "with_vectors": "vector" in seed.query_config.get("returned_fields", []),
    }
    if seed.metric in {"hamming", "jaccard"}:
        warnings.append("qdrant_binary_set_metric_not_in_table1")
    return TranslationResult(seed.target, seed.metric, collection, seed.index_config, query, quantization or {}, tuple(warnings))
def translate_weaviate(seed: MaterializedSeed) -> TranslationResult:
    warnings = []
    collection = {
        "class": "VortexGenerated",
        "vectorizer": "none",
        "vectorIndexType": _weaviate_index_type(seed),
        "vectorIndexConfig": _weaviate_vector_index_config(seed),
    }
    query = {
        "nearVector": {"vector": seed.query_vector},
        "limit": seed.top_k,
        "where": _logical_filter(seed),
        "return_distance": True,
    }
    if seed.query_config.get("threshold") is not None:
        query["distance_threshold"] = _threshold_value(seed)
        warnings.append("weaviate_threshold_requires_query_syntax_support_check")
    return TranslationResult(
        seed.target,
        seed.metric,
        collection,
        seed.index_config,
        query,
        _weaviate_quantization(seed),
        tuple(warnings),
    )
def translate_milvus(seed: MaterializedSeed) -> TranslationResult:
    binary = seed.metric in {"hamming", "jaccard"}
    index = {
        "index_type": _milvus_index_type(seed, binary),
        "metric_type": _milvus_metric(seed.metric),
        "params": _milvus_index_params(seed),
    }
    query = {
        "limit": seed.top_k,
        "expr": _milvus_expr(seed),
        "search_params": _milvus_search_params(seed),
        "output_fields": ["id"],
    }
    return TranslationResult(
        seed.target,
        seed.metric,
        {"schema": "id/vector/category", "binary": binary},
        index,
        query,
        seed.quantization_config,
        (),
    )
def translate_faiss(seed: MaterializedSeed) -> TranslationResult:
    index = {
        "factory": _faiss_factory(seed),
        "metric": _faiss_metric(seed.metric),
        "requires_training": _faiss_requires_training(seed),
    }
    query = {
        "k": seed.top_k,
        "nprobe": seed.query_config.get("search_params", {}).get("nprobe"),
        "efSearch": seed.query_config.get("search_params", {}).get("efSearch"),
    }
    warnings = []
    if seed.metric == "jaccard":
        warnings.append("faiss_jaccard_uses_python_compatible_path")
    return TranslationResult(seed.target, seed.metric, {}, index, query, seed.quantization_config, tuple(warnings))
def _qdrant_distance(metric: str) -> str:
    return {"l1": "Manhattan", "l2": "Euclid", "cosine": "Cosine", "ip": "Dot"}[metric]
def _qdrant_quantization(seed: MaterializedSeed) -> dict[str, object] | None:
    kind = seed.quantization_config.get("kind")
    params = seed.quantization_config.get("params", {})
    if kind == "none":
        return None
    if kind == "scalar":
        return {"scalar": {"type": "int8", "always_ram": bool(params.get("always_ram", False))}}
    if kind == "product":
        return {"product": {"compression": "x16" if int(params.get("nbits", 8)) <= 4 else "x8"}}
    if kind == "binary":
        return {"binary": {"always_ram": bool(params.get("always_ram", False))}}
    return None
def _qdrant_search_params(seed: MaterializedSeed) -> dict[str, object]:
    params = dict(seed.query_config.get("search_params") if isinstance(seed.query_config.get("search_params"), dict) else {})
    quant_params = seed.quantization_config.get("params")
    if isinstance(quant_params, dict) and seed.quantization_config.get("kind") != "none":
        params["quantization"] = {
            key: quant_params[key]
            for key in ("ignore", "rescore", "oversampling")
            if key in quant_params
        }
    return params
def _weaviate_index_type(seed: MaterializedSeed) -> str:
    if seed.index_config.get("kind") == "dynamic":
        return "dynamic"
    if seed.index_config.get("kind") == "hnsw":
        return "hnsw"
    return "flat"
def _weaviate_vector_index_config(seed: MaterializedSeed) -> dict[str, object]:
    config = {"distance": {"l1": "manhattan", "l2": "l2-squared", "cosine": "cosine", "ip": "dot", "hamming": "hamming"}[seed.metric]}
    params = seed.index_config.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    if seed.index_config.get("kind") == "hnsw":
        config.update(
            {
                "maxConnections": int(params.get("max_connections", 32)),
                "efConstruction": int(params.get("ef_construction", 128)),
                "filterStrategy": params.get("filter_strategy", "acorn"),
            }
        )
    if seed.index_config.get("kind") == "dynamic":
        config["threshold"] = int(params.get("threshold", 10000))
    config.update(_weaviate_quantization(seed))
    return config
def _weaviate_quantization(seed: MaterializedSeed) -> dict[str, object]:
    kind = seed.quantization_config.get("kind")
    params = seed.quantization_config.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    if kind == "scalar":
        return {"sq": {"enabled": True, "rescoreLimit": int(params.get("rescore_limit", 100))}}
    if kind == "product":
        return {"pq": {"enabled": True, "segments": int(params.get("segments", 0)), "centroids": 2 ** int(params.get("nbits", 8))}}
    if kind == "binary":
        return {"bq": {"enabled": True, "rescoreLimit": int(params.get("rescore_limit", 100))}}
    if kind == "rq":
        return {"rq": {"enabled": True, "bits": int(params.get("bits", 8)), "rescoreLimit": int(params.get("rescore_limit", 100))}}
    return {}
def _milvus_metric(metric: str) -> str:
    return {"l2": "L2", "ip": "IP", "cosine": "COSINE", "hamming": "HAMMING", "jaccard": "JACCARD"}[metric]
def _milvus_index_type(seed: MaterializedSeed, binary: bool) -> str:
    if binary:
        return "BIN_FLAT"
    if seed.quantization_config.get("kind") == "scalar":
        return "IVF_SQ8"
    if seed.quantization_config.get("kind") == "product":
        return "IVF_PQ"
    if seed.index_config.get("kind") == "ivf_flat":
        return "IVF_FLAT"
    if seed.index_config.get("kind") == "hnsw":
        return "HNSW"
    return "FLAT"
def _milvus_index_params(seed: MaterializedSeed) -> dict[str, object]:
    params = dict(seed.index_config.get("params") if isinstance(seed.index_config.get("params"), dict) else {})
    if seed.quantization_config.get("kind") == "scalar":
        params.setdefault("nlist", min(128, max(1, len(seed.candidate_ids))))
    if seed.quantization_config.get("kind") == "product":
        qparams = seed.quantization_config.get("params")
        qparams = dict(qparams) if isinstance(qparams, dict) else {}
        params.setdefault("nlist", min(128, max(1, len(seed.candidate_ids))))
        params["m"] = int(qparams.get("segments", 1))
        params["nbits"] = int(qparams.get("nbits", 8))
    return params
def _milvus_search_params(seed: MaterializedSeed) -> dict[str, object]:
    params = dict(seed.query_config.get("search_params") if isinstance(seed.query_config.get("search_params"), dict) else {})
    if seed.quantization_config.get("kind") in {"scalar", "product"}:
        params.setdefault("nprobe", 8)
    return params
def _milvus_expr(seed: MaterializedSeed) -> str | None:
    filter_config = seed.query_config.get("filter")
    if not isinstance(filter_config, dict):
        return None
    if filter_config.get("field") == "category" and filter_config.get("op") == "eq":
        return f'category == "{filter_config["value"]}"'
    return None
def _faiss_metric(metric: str) -> str:
    if metric == "ip" or metric == "cosine":
        return "METRIC_INNER_PRODUCT"
    if metric == "l1":
        return "METRIC_L1"
    if metric == "hamming":
        return "HAMMING"
    if metric == "jaccard":
        return "JACCARD_COMPATIBLE"
    return "METRIC_L2"
def _faiss_factory(seed: MaterializedSeed) -> str:
    kind = seed.index_config.get("kind")
    quant = seed.quantization_config.get("kind")
    if seed.metric == "hamming":
        return str(kind)
    if quant == "scalar":
        return "IndexScalarQuantizer"
    if quant == "product" and kind == "ivf_flat":
        return "IndexIVFPQ"
    if quant == "product":
        return "IndexPQ"
    if kind == "hnsw":
        return "IndexHNSWFlat"
    if kind == "ivf_flat":
        return "IndexIVFFlat"
    if kind == "lsh":
        return "IndexLSH"
    return "IndexFlat"
def _faiss_requires_training(seed: MaterializedSeed) -> bool:
    return _faiss_factory(seed) in {"IndexIVFFlat", "IndexIVFPQ", "IndexPQ", "IndexScalarQuantizer"}
def _logical_filter(seed: MaterializedSeed):
    return seed.query_config.get("filter")
def _threshold_value(seed: MaterializedSeed):
    threshold = seed.query_config.get("threshold")
    if isinstance(threshold, dict):
        return threshold.get("value")
    return None
