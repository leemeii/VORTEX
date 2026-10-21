from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass

from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult


_METRIC_TO_WEAVIATE = {
    "l1": "manhattan",
    "l2": "l2-squared",
    "cosine": "cosine",
    "ip": "dot",
    "hamming": "hamming",
}


@dataclass(frozen=True)
class WeaviateConnectionConfig:
    url: str = "http://localhost:8080"


class WeaviateAdapter:
    def __init__(self, config: WeaviateConnectionConfig):
        self.config = config

    def validate_metric(self, metric: str) -> str:
        normalized = metric.lower()
        if normalized not in _METRIC_TO_WEAVIATE:
            raise ValueError(f"Weaviate dense validation does not support metric: {metric}")
        return _METRIC_TO_WEAVIATE[normalized]

    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        class_name = _class_name(seed.seed_id, uuid.uuid4().hex)
        try:
            self._create_class(class_name, seed)
            for index, (candidate_id, vector) in enumerate(zip(seed.candidate_ids, seed.candidate_vectors)):
                self._insert_object(class_name, candidate_id, vector, _payload(seed, index, candidate_id))
            where_clause = _where_clause(seed)
            payload = {
                "query": (
                    "{ Get { "
                    f"{class_name}("
                    f"nearVector:{{vector:{json.dumps(seed.query_vector)}}} "
                    f"limit:{seed.top_k}"
                    f"{where_clause}"
                    ") "
                    "{ source_id _additional { distance id } } "
                    "} }"
                )
            }
            response = self._request("POST", "/v1/graphql", payload)
            rows = response["data"]["Get"][class_name]
            return QdrantSearchResult(
                ordered_ids=[int(row["source_id"]) for row in rows],
                scores=[float(row["_additional"]["distance"]) for row in rows],
                raw={"class": class_name, "metric": seed.metric},
            )
        finally:
            try:
                self._request("DELETE", f"/v1/schema/{class_name}", None)
            except Exception:
                pass

    def _create_class(self, class_name: str, seed: MaterializedSeed) -> None:
        self._request(
            "POST",
            "/v1/schema",
            {
                "class": class_name,
                "vectorizer": "none",
                "vectorIndexType": _index_type(seed),
                "vectorIndexConfig": _vector_index_config(self.validate_metric(seed.metric), seed),
                "properties": [
                    {"name": "source_id", "dataType": ["int"]},
                    {"name": "category", "dataType": ["text"]},
                    {"name": "parity", "dataType": ["text"]},
                ],
            },
        )

    def _insert_object(self, class_name: str, source_id: int, vector: list[float], payload: dict[str, object]) -> None:
        self._request(
            "POST",
            "/v1/objects",
            {
                "class": class_name,
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{class_name}/{source_id}")),
                "properties": payload,
                "vector": vector,
            },
        )

    def _request(self, method: str, path: str, payload: dict[str, object] | None) -> dict[str, object]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.config.url.rstrip("/") + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
                if not body:
                    return {}
                return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Weaviate HTTP {exc.code} {exc.reason}: {body}") from exc


def _class_name(seed_id: str, execution_token: str) -> str:
    return "Vortex" + uuid.uuid5(uuid.NAMESPACE_URL, f"{seed_id}/{execution_token}").hex


def _payload(seed: MaterializedSeed, index: int, candidate_id: int) -> dict[str, object]:
    if seed.candidate_payloads:
        return dict(seed.candidate_payloads[index])
    return {"source_id": int(candidate_id), "category": f"bucket_{int(candidate_id) % 4}", "parity": "even"}


def _where_clause(seed: MaterializedSeed) -> str:
    filter_config = seed.query_config.get("filter")
    if not isinstance(filter_config, dict):
        return ""
    if filter_config.get("field") != "category" or filter_config.get("op") != "eq":
        return ""
    value = json.dumps(str(filter_config["value"]))
    return f' where:{{path:["category"],operator:Equal,valueText:{value}}}'


def _index_type(seed: MaterializedSeed) -> str:
    if seed.index_config.get("kind") == "dynamic":
        return "dynamic"
    return "hnsw" if seed.index_config.get("kind") == "hnsw" else "flat"


def _vector_index_config(distance: str, seed: MaterializedSeed) -> dict[str, object]:
    config: dict[str, object] = {"distance": distance}
    params = seed.index_config.get("params")
    if seed.index_config.get("kind") == "hnsw" and isinstance(params, dict):
        config.update(
            {
                "maxConnections": int(params.get("max_connections", 32)),
                "efConstruction": int(params.get("ef_construction", 128)),
                "dynamicEfFactor": 8 if params.get("dynamic_ef") else 0,
                "filterStrategy": params.get("filter_strategy", "acorn"),
            }
        )
    if seed.index_config.get("kind") == "dynamic" and isinstance(params, dict):
        config.update(
            {
                "threshold": int(params.get("threshold", 10000)),
                "hnsw": _dynamic_hnsw_config(params.get("hnsw")),
                "flat": _dynamic_flat_config(params.get("flat")),
            }
        )
    if seed.index_config.get("kind") == "flat" and isinstance(params, dict):
        if "vector_cache_max_objects" in params:
            config["vectorCacheMaxObjects"] = int(params["vector_cache_max_objects"])
    config.update(_weaviate_quantization_config(seed))
    return config


def _dynamic_hnsw_config(params: object) -> dict[str, object]:
    params = dict(params) if isinstance(params, dict) else {}
    return {
        "efConstruction": int(params.get("ef_construction", 128)),
        "maxConnections": int(params.get("max_connections", 32)),
    }


def _dynamic_flat_config(params: object) -> dict[str, object]:
    params = dict(params) if isinstance(params, dict) else {}
    return {"vectorCacheMaxObjects": int(params.get("vector_cache_max_objects", 100000))}


def _weaviate_quantization_config(seed: MaterializedSeed) -> dict[str, object]:
    kind = seed.quantization_config.get("kind")
    params = seed.quantization_config.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    if kind == "scalar":
        return {
            "sq": {
                "enabled": True,
                "rescoreLimit": int(params.get("rescore_limit", 100)),
                "trainingLimit": int(params.get("training_limit", 100000)),
            }
        }
    if kind == "product":
        return {
            "pq": {
                "enabled": True,
                "segments": int(params.get("segments", 0)),
                "centroids": 2 ** int(params.get("nbits", 8)),
                "trainingLimit": int(params.get("training_limit", 100000)),
            }
        }
    if kind == "binary":
        return {
            "bq": {
                "enabled": True,
                "rescoreLimit": int(params.get("rescore_limit", 100)),
            }
        }
    if kind == "rq":
        return {
            "rq": {
                "enabled": True,
                "bits": int(params.get("bits", 8)),
                "rescoreLimit": int(params.get("rescore_limit", 100)),
            }
        }
    return {}
