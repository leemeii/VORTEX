from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Capability:
    target: str
    component: str
    name: str
    params: tuple[str, ...]
    metrics: tuple[str, ...]
    source: str
    executable: bool


FLOAT_METRICS = ("l1", "l2", "cosine", "ip")
BINARY_METRICS = ("hamming",)
SET_METRICS = ("jaccard",)


_CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        "qdrant",
        "index",
        "hnsw",
        ("m", "ef_construct", "on_disk"),
        FLOAT_METRICS,
        "Qdrant collections/search docs",
        True,
    ),
    Capability(
        "qdrant",
        "query",
        "filter",
        ("must", "should", "must_not", "FieldCondition", "MatchValue"),
        FLOAT_METRICS,
        "Qdrant filtering docs",
        True,
    ),
    Capability(
        "qdrant",
        "query",
        "search_params",
        ("hnsw_ef", "exact", "indexed_only"),
        FLOAT_METRICS,
        "Qdrant search docs",
        True,
    ),
    Capability(
        "qdrant",
        "query",
        "score_threshold",
        ("score_threshold",),
        FLOAT_METRICS,
        "Qdrant search docs",
        True,
    ),
    Capability(
        "qdrant",
        "query",
        "result_form",
        ("with_payload", "with_vectors", "offset"),
        FLOAT_METRICS,
        "Qdrant search docs",
        True,
    ),
    Capability(
        "qdrant",
        "quantization",
        "scalar",
        ("type", "always_ram", "rescore", "oversampling", "ignore"),
        FLOAT_METRICS,
        "Qdrant quantization docs",
        True,
    ),
    Capability(
        "qdrant",
        "quantization",
        "product",
        ("compression", "always_ram", "rescore", "oversampling", "ignore"),
        FLOAT_METRICS,
        "Qdrant quantization docs",
        True,
    ),
    Capability(
        "qdrant",
        "quantization",
        "binary",
        ("always_ram", "rescore", "oversampling", "ignore"),
        FLOAT_METRICS,
        "Qdrant quantization docs",
        True,
    ),
    Capability(
        "weaviate",
        "index",
        "hnsw",
        ("ef", "efConstruction", "maxConnections", "filterStrategy", "flatSearchCutoff"),
        FLOAT_METRICS + BINARY_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "weaviate",
        "index",
        "flat",
        ("vectorCacheMaxObjects",),
        FLOAT_METRICS + BINARY_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "weaviate",
        "index",
        "dynamic",
        ("threshold", "hnsw", "flat"),
        FLOAT_METRICS,
        "Weaviate vector index docs",
        False,
    ),
    Capability(
        "weaviate",
        "query",
        "where_filter",
        ("path", "operator", "valueText"),
        FLOAT_METRICS + BINARY_METRICS,
        "Weaviate filtering docs",
        True,
    ),
    Capability(
        "weaviate",
        "quantization",
        "sq",
        ("enabled", "rescoreLimit", "trainingLimit"),
        FLOAT_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "weaviate",
        "quantization",
        "pq",
        ("enabled", "segments", "centroids", "trainingLimit"),
        FLOAT_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "weaviate",
        "quantization",
        "bq",
        ("enabled", "rescoreLimit", "cache"),
        FLOAT_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "weaviate",
        "quantization",
        "rq",
        ("enabled", "bits", "rescoreLimit", "cache"),
        FLOAT_METRICS,
        "Weaviate vector index docs",
        True,
    ),
    Capability(
        "milvus",
        "index",
        "flat",
        (),
        ("l2", "ip", "cosine"),
        "Milvus index docs",
        True,
    ),
    Capability(
        "milvus",
        "index",
        "hnsw",
        ("M", "efConstruction", "ef"),
        ("l2", "ip", "cosine"),
        "Milvus index docs",
        True,
    ),
    Capability(
        "milvus",
        "index",
        "ivf_flat",
        ("nlist", "nprobe"),
        ("l2", "ip", "cosine"),
        "Milvus IVF docs",
        True,
    ),
    Capability(
        "milvus",
        "index",
        "ivf_sq8",
        ("nlist", "nprobe"),
        ("l2", "ip", "cosine"),
        "Milvus index docs",
        True,
    ),
    Capability(
        "milvus",
        "index",
        "ivf_pq",
        ("nlist", "m", "nbits", "nprobe"),
        ("l2", "ip", "cosine"),
        "Milvus IVF_PQ docs",
        True,
    ),
    Capability(
        "milvus",
        "query",
        "scalar_filter",
        ("expr",),
        ("l2", "ip", "cosine", "hamming", "jaccard"),
        "Milvus scalar index/filter docs",
        True,
    ),
    Capability(
        "milvus",
        "query",
        "range_search",
        ("radius", "range_filter", "max_empty_result_buckets"),
        ("l2", "ip", "cosine"),
        "Milvus index/search docs",
        False,
    ),
    Capability(
        "faiss",
        "index",
        "flat",
        ("IndexFlatL2", "IndexFlatIP", "IndexFlat"),
        ("l1", "l2", "ip", "cosine"),
        "Faiss indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "index",
        "hnsw",
        ("IndexHNSWFlat", "M", "efSearch"),
        ("l2", "ip", "cosine"),
        "Faiss indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "index",
        "ivf_flat",
        ("IndexIVFFlat", "nlist", "nprobe"),
        ("l2", "ip"),
        "Faiss indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "quantization",
        "scalar",
        ("IndexScalarQuantizer", "QT_8bit", "QT_6bit", "QT_4bit"),
        ("l1", "l2", "ip", "cosine"),
        "Faiss indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "quantization",
        "product",
        ("IndexPQ", "IndexIVFPQ", "M", "nbits"),
        ("l2", "ip"),
        "Faiss indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "index",
        "binary",
        ("IndexBinaryFlat", "IndexBinaryIVF", "IndexBinaryHNSW", "IndexBinaryHash", "IndexBinaryMultiHash"),
        BINARY_METRICS,
        "Faiss binary indexes wiki",
        True,
    ),
    Capability(
        "faiss",
        "index",
        "lsh",
        ("IndexLSH", "nbits"),
        ("l2", "ip", "cosine"),
        "Faiss indexes wiki",
        True,
    ),
)


def capabilities_for(target: str, metric: str, *, executable_only: bool = False) -> tuple[Capability, ...]:
    normalized_target = target.lower()
    normalized_metric = metric.lower()
    return tuple(
        capability
        for capability in _CAPABILITIES
        if capability.target == normalized_target
        and normalized_metric in capability.metrics
        and (capability.executable or not executable_only)
    )


def capability_names(target: str, metric: str, component: str | None = None) -> tuple[str, ...]:
    capabilities = capabilities_for(target, metric)
    return tuple(
        capability.name
        for capability in capabilities
        if component is None or capability.component == component
    )


def capability_manifest() -> list[dict[str, object]]:
    return [
        {
            "target": capability.target,
            "component": capability.component,
            "name": capability.name,
            "params": list(capability.params),
            "metrics": list(capability.metrics),
            "source": capability.source,
            "executable": capability.executable,
        }
        for capability in _CAPABILITIES
    ]
