from __future__ import annotations

import uuid
from dataclasses import dataclass

from vortex.materialize import MaterializedSeed


_METRIC_TO_QDRANT = {
    "l1": "Manhattan",
    "l2": "Euclid",
    "cosine": "Cosine",
    "ip": "Dot",
}


@dataclass(frozen=True)
class QdrantConnectionConfig:
    url: str = "http://localhost:6333"
    prefer_grpc: bool = False


@dataclass(frozen=True)
class QdrantSearchResult:
    ordered_ids: list[int]
    scores: list[float]
    raw: dict[str, object]


class QdrantAdapter:
    def __init__(self, config: QdrantConnectionConfig):
        self.config = config

    def validate_metric(self, metric: str) -> str:
        normalized = metric.lower()
        if normalized not in _METRIC_TO_QDRANT:
            raise ValueError(f"Qdrant dense validation does not support metric: {metric}")
        return _METRIC_TO_QDRANT[normalized]

    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        qdrant = _import_qdrant()
        client = qdrant.QdrantClient(url=self.config.url, prefer_grpc=self.config.prefer_grpc)
        collection_name = _collection_name(seed.seed_id, uuid.uuid4().hex)
        distance_name = self.validate_metric(seed.metric)
        distance = getattr(qdrant.models.Distance, distance_name.upper())
        try:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=qdrant.models.VectorParams(size=seed.vector_dimension, distance=distance),
                quantization_config=_qdrant_quantization(qdrant, seed),
            )
            client.upsert(
                collection_name=collection_name,
                points=[
                    qdrant.models.PointStruct(
                        id=int(candidate_id),
                        vector=vector,
                        payload=_payload(seed, index, candidate_id),
                    )
                    for index, (candidate_id, vector) in enumerate(zip(seed.candidate_ids, seed.candidate_vectors))
                ],
            )
            response = client.query_points(
                collection_name=collection_name,
                query=seed.query_vector,
                limit=seed.top_k,
                query_filter=_qdrant_filter(qdrant, seed),
                search_params=_qdrant_search_params(qdrant, seed),
                score_threshold=_score_threshold(seed),
                with_payload=False,
                with_vectors=False,
            )
            points = list(response.points)
            return QdrantSearchResult(
                ordered_ids=[int(point.id) for point in points],
                scores=[float(point.score) for point in points],
                raw={"collection": collection_name, "metric": seed.metric},
            )
        finally:
            try:
                client.delete_collection(collection_name=collection_name)
            except Exception:
                pass


def _collection_name(seed_id: str, execution_token: str) -> str:
    return "vortex_" + uuid.uuid5(uuid.NAMESPACE_URL, f"{seed_id}/{execution_token}").hex


def _payload(seed: MaterializedSeed, index: int, candidate_id: int) -> dict[str, object]:
    if seed.candidate_payloads:
        payload = dict(seed.candidate_payloads[index])
    else:
        payload = {"source_id": int(candidate_id), "category": f"bucket_{int(candidate_id) % 4}"}
    payload["seed_id"] = seed.seed_id
    return payload


def _qdrant_filter(qdrant, seed: MaterializedSeed):
    filter_config = seed.query_config.get("filter")
    if not isinstance(filter_config, dict):
        return None
    if filter_config.get("field") != "category" or filter_config.get("op") != "eq":
        return None
    return qdrant.models.Filter(
        must=[
            qdrant.models.FieldCondition(
                key="category",
                match=qdrant.models.MatchValue(value=str(filter_config["value"])),
            )
        ]
    )


def _qdrant_search_params(qdrant, seed: MaterializedSeed):
    search_params = seed.query_config.get("search_params")
    if not isinstance(search_params, dict) or not search_params:
        search_params = {}
    kwargs = {}
    if "exact" in search_params:
        kwargs["exact"] = bool(search_params["exact"])
    if "hnsw_ef" in search_params:
        kwargs["hnsw_ef"] = int(search_params["hnsw_ef"])
    if "indexed_only" in search_params:
        kwargs["indexed_only"] = bool(search_params["indexed_only"])
    quantization = _qdrant_quantization_search_params(qdrant, seed)
    if quantization is not None:
        kwargs["quantization"] = quantization
    return qdrant.models.SearchParams(**kwargs) if kwargs else None


def _qdrant_quantization_search_params(qdrant, seed: MaterializedSeed):
    config = seed.quantization_config
    params = config.get("params") if isinstance(config.get("params"), dict) else {}
    if config.get("kind") == "none" or not params:
        return None
    if not hasattr(qdrant.models, "QuantizationSearchParams"):
        return None
    kwargs = {}
    if "ignore" in params:
        kwargs["ignore"] = bool(params["ignore"])
    if "rescore" in params:
        kwargs["rescore"] = bool(params["rescore"])
    if "oversampling" in params:
        kwargs["oversampling"] = float(params["oversampling"])
    return qdrant.models.QuantizationSearchParams(**kwargs) if kwargs else None


def _qdrant_quantization(qdrant, seed: MaterializedSeed):
    config = seed.quantization_config
    kind = config.get("kind")
    params = config.get("params") if isinstance(config.get("params"), dict) else {}
    if kind == "none" or seed.metric in {"hamming", "jaccard"}:
        return None
    if kind == "scalar":
        return qdrant.models.ScalarQuantization(
            scalar=qdrant.models.ScalarQuantizationConfig(
                type=qdrant.models.ScalarType.INT8,
                always_ram=bool(params.get("always_ram", False)),
            )
        )
    if kind == "product":
        compression = _qdrant_compression_ratio(qdrant, int(params.get("nbits", 8)))
        return qdrant.models.ProductQuantization(
            product=qdrant.models.ProductQuantizationConfig(
                compression=compression,
                always_ram=bool(params.get("always_ram", False)),
            )
        )
    if kind == "binary":
        return qdrant.models.BinaryQuantization(
            binary=qdrant.models.BinaryQuantizationConfig(
                always_ram=bool(params.get("always_ram", False)),
            )
        )
    return None


def _qdrant_compression_ratio(qdrant, nbits: int):
    # Qdrant's product quantization enum is ratio-based, not nbits-based.
    name = "X16" if nbits <= 4 else "X8"
    return getattr(qdrant.models.CompressionRatio, name)


def _score_threshold(seed: MaterializedSeed) -> float | None:
    threshold = seed.query_config.get("threshold")
    if not isinstance(threshold, dict):
        return None
    value = threshold.get("value")
    return float(value) if isinstance(value, (float, int)) else None


def _import_qdrant():
    try:
        import qdrant_client as qdrant
    except ImportError as exc:
        raise RuntimeError("qdrant-client is required for Qdrant validation") from exc
    return qdrant
