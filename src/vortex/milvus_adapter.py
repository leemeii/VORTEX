from __future__ import annotations
import uuid
from dataclasses import dataclass
from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult
_METRIC_TO_MILVUS = {
    "l2": "L2",
    "cosine": "COSINE",
    "ip": "IP",
    "hamming": "HAMMING",
    "jaccard": "JACCARD",
}
@dataclass(frozen=True)
class MilvusConnectionConfig:
    host: str = "localhost"
    port: int = 19530
class MilvusAdapter:
    def __init__(self, config: MilvusConnectionConfig):
        self.config = config
    def validate_metric(self, metric: str) -> str:
        normalized = metric.lower()
        if normalized not in _METRIC_TO_MILVUS:
            raise ValueError(f"Milvus dense validation does not support metric: {metric}")
        return _METRIC_TO_MILVUS[normalized]
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        pymilvus = _import_pymilvus()
        execution_token = uuid.uuid4().hex
        alias = _alias(seed.seed_id, execution_token)
        collection_name = _collection_name(seed.seed_id, execution_token)
        metric_type = self.validate_metric(seed.metric)
        pymilvus.connections.connect(alias=alias, host=self.config.host, port=str(self.config.port))
        try:
            binary = seed.metric in {"hamming", "jaccard"}
            vector_dim = _binary_dim(seed.vector_dimension) if binary else seed.vector_dimension
            vector_type = pymilvus.DataType.BINARY_VECTOR if binary else pymilvus.DataType.FLOAT_VECTOR
            fields = [
                pymilvus.FieldSchema(name="id", dtype=pymilvus.DataType.INT64, is_primary=True),
                pymilvus.FieldSchema(name="vector", dtype=vector_type, dim=vector_dim),
                pymilvus.FieldSchema(name="category", dtype=pymilvus.DataType.VARCHAR, max_length=32),
            ]
            schema = pymilvus.CollectionSchema(fields=fields, description="VORTEX seed validation")
            collection = pymilvus.Collection(collection_name, schema=schema, using=alias)
            vectors = _binary_vectors(seed) if binary else seed.candidate_vectors
            query = _binary_query(seed) if binary else seed.query_vector
            collection.insert([seed.candidate_ids, vectors, _categories(seed)])
            collection.flush()
            collection.create_index(
                field_name="vector",
                index_params={
                    "index_type": _index_type(seed, binary),
                    "metric_type": metric_type,
                    "params": _index_params(seed),
                },
            )
            collection.load()
            results = collection.search(
                data=[query],
                anns_field="vector",
                param={"metric_type": metric_type, "params": _search_params(seed)},
                limit=seed.top_k,
                expr=_expr(seed),
                output_fields=["id"],
            )
            hits = list(results[0])
            return QdrantSearchResult(
                ordered_ids=[int(hit.id) for hit in hits],
                scores=[float(hit.distance) for hit in hits],
                raw={"collection": collection_name, "metric": seed.metric},
            )
        finally:
            try:
                pymilvus.utility.drop_collection(collection_name, using=alias)
            except Exception:
                pass
            pymilvus.connections.disconnect(alias=alias)
def _import_pymilvus():
    try:
        import pymilvus
    except ImportError as exc:
        raise RuntimeError("pymilvus is required for Milvus validation") from exc
    return pymilvus
def _collection_name(seed_id: str, execution_token: str) -> str:
    return "vortex_" + uuid.uuid5(uuid.NAMESPACE_URL, f"{seed_id}/{execution_token}").hex[:24]
def _alias(seed_id: str, execution_token: str) -> str:
    return "vortex_" + uuid.uuid5(uuid.NAMESPACE_DNS, f"{seed_id}/{execution_token}").hex[:16]
def _index_type(seed: MaterializedSeed, binary: bool) -> str:
    if binary:
        return "BIN_FLAT"
    quantization_kind = seed.quantization_config.get("kind")
    if quantization_kind == "scalar":
        return "IVF_SQ8"
    if quantization_kind == "product":
        return "IVF_PQ"
    kind = seed.index_config.get("kind")
    if kind == "ivf_flat":
        return "IVF_FLAT"
    if kind == "hnsw":
        return "HNSW"
    return "FLAT"
def _index_params(seed: MaterializedSeed) -> dict[str, object]:
    params = seed.index_config.get("params")
    index_params = dict(params) if isinstance(params, dict) else {}
    quantization_params = seed.quantization_config.get("params")
    quantization_params = dict(quantization_params) if isinstance(quantization_params, dict) else {}
    quantization_kind = seed.quantization_config.get("kind")
    if quantization_kind == "scalar":
        index_params["nlist"] = min(int(index_params.get("nlist", 128)), max(1, len(seed.candidate_ids)))
    elif quantization_kind == "product":
        index_params["nlist"] = min(int(index_params.get("nlist", 128)), max(1, len(seed.candidate_ids)))
        index_params["m"] = int(quantization_params.get("segments", 1))
        index_params["nbits"] = int(quantization_params.get("nbits", 8))
    return index_params
def _search_params(seed: MaterializedSeed) -> dict[str, object]:
    params = seed.query_config.get("search_params")
    search_params = dict(params) if isinstance(params, dict) else {}
    if seed.quantization_config.get("kind") in {"scalar", "product"}:
        search_params.setdefault("nprobe", 8)
    return search_params
def _categories(seed: MaterializedSeed) -> list[str]:
    if seed.candidate_payloads:
        return [str(payload.get("category", "bucket_0")) for payload in seed.candidate_payloads]
    return [f"bucket_{int(candidate_id) % 4}" for candidate_id in seed.candidate_ids]
def _expr(seed: MaterializedSeed) -> str | None:
    filter_config = seed.query_config.get("filter")
    if not isinstance(filter_config, dict):
        return None
    if filter_config.get("field") != "category" or filter_config.get("op") != "eq":
        return None
    value = str(filter_config["value"]).replace("\\", "\\\\").replace('"', '\\"')
    return f'category == "{value}"'
def _binary_dim(dimension: int) -> int:
    return ((dimension + 7) // 8) * 8
def _binary_vectors(seed: MaterializedSeed) -> list[bytes]:
    if seed.metric == "hamming":
        return [_pack_bit_list(vector, seed.vector_dimension) for vector in seed.candidate_vectors]
    return [_pack_set(vector, seed.vector_dimension) for vector in seed.candidate_vectors]
def _binary_query(seed: MaterializedSeed) -> bytes:
    if seed.metric == "hamming":
        return _pack_bit_list(seed.query_vector, seed.vector_dimension)
    return _pack_set(seed.query_vector, seed.vector_dimension)
def _pack_set(values, dimension: int) -> bytes:
    bits = [0] * _binary_dim(dimension)
    for value in values:
        index = int(value)
        if 0 <= index < dimension:
            bits[index] = 1
    return _pack_bit_list(bits, len(bits))
def _pack_bit_list(values, dimension: int) -> bytes:
    import numpy as np
    padded_dim = _binary_dim(dimension)
    bits = [int(value) for value in values] + [0] * (padded_dim - len(values))
    return np.packbits(np.asarray(bits, dtype="uint8")).tobytes()
