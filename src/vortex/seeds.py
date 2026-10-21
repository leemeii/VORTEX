from __future__ import annotations
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Iterator
from vortex.datasets import AnnDataset, datasets_for_metric
from vortex.target_capabilities import capability_names
from vortex.targets import get_target
@dataclass(frozen=True)
class SeedRecord:
    seed_id: str
    target: str
    metric: str
    dataset: str
    query_index: int
    config_index: int
    vector_dimension: int
    vector_representation: str
    top_k: int
    candidate_sample: dict[str, int | str]
    index_config: dict[str, object]
    query_config: dict[str, object]
    quantization_config: dict[str, object]
def iter_seed_records(
    target: str,
    metric: str,
    limit: int | None = None,
    configs_per_query: int = 1,
) -> Iterator[SeedRecord]:
    if configs_per_query <= 0:
        raise ValueError("configs_per_query must be positive")
    normalized_target = target.lower()
    normalized_metric = metric.lower()
    target_spec = get_target(normalized_target)
    if normalized_metric not in target_spec.metrics:
        raise ValueError(f"{normalized_target} does not support metric {normalized_metric}")
    emitted = 0
    for dataset in datasets_for_metric(normalized_metric):
        for query_index in range(dataset.query_count):
            for config_index in range(configs_per_query):
                if limit is not None and emitted >= limit:
                    return
                yield _make_seed_record(
                    normalized_target,
                    normalized_metric,
                    dataset,
                    query_index,
                    config_index,
                    configs_per_query,
                )
                emitted += 1
def seed_to_json(record: SeedRecord) -> str:
    return json.dumps(asdict(record), sort_keys=True, separators=(",", ":"))
def _make_seed_record(
    target: str,
    metric: str,
    dataset: AnnDataset,
    query_index: int,
    config_index: int,
    configs_per_query: int,
) -> SeedRecord:
    seed_id = f"{target}/{metric}/{dataset.name}/q{query_index:06d}/cfg{config_index:03d}"
    rng = random.Random(_stable_u32(seed_id))
    profile = _profile_for(target, metric, query_index, config_index, configs_per_query)
    top_k = _profile_top_k(profile, rng)
    candidate_size = _profile_candidate_size(profile, top_k, rng)
    index_config = {**_random_index_config(target, metric, dataset, candidate_size, profile, rng), "profile": profile}
    query_config = _random_query_config(target, metric, top_k, index_config, profile, rng)
    quantization_config = _random_quantization_config(target, metric, dataset, index_config, profile, rng)
    covered_capabilities = _covered_capabilities(target, metric, index_config, query_config, quantization_config)
    return SeedRecord(
        seed_id=seed_id,
        target=target,
        metric=metric,
        dataset=dataset.name,
        query_index=query_index,
        config_index=config_index,
        vector_dimension=dataset.dimensions,
        vector_representation=dataset.representation,
        top_k=top_k,
        candidate_sample={
            "strategy": "deterministic_mixed_neighbors_random",
            "size": candidate_size,
            "seed": _stable_u32(seed_id),
        },
        index_config={**index_config, "covered_capabilities": covered_capabilities["index"]},
        query_config={**query_config, "covered_capabilities": covered_capabilities["query"]},
        quantization_config={**quantization_config, "covered_capabilities": covered_capabilities["quantization"]},
    )
_DENSE_PROFILES = (
    "baseline_flat",
    "filtered_flat",
    "threshold_flat",
    "hnsw_params",
    "hnsw_filter_threshold",
    "scalar_quantized",
    "product_quantized",
    "ivf_params",
    "wide_topk_payload",
    "qdrant_indexed_only",
    "qdrant_quantization_ignore",
    "weaviate_filter_sweep",
    "weaviate_dynamic_index",
    "milvus_range_search",
    "faiss_lsh",
)
_BINARY_PROFILES = (
    "baseline_binary_flat",
    "filtered_binary_flat",
    "threshold_binary_flat",
    "binary_index_params",
    "wide_topk_payload",
    "binary_ivf_index",
    "binary_hash_index",
    "binary_multihash_index",
)
def _profile_for(target: str, metric: str, query_index: int, config_index: int, configs_per_query: int) -> str:
    profiles = _BINARY_PROFILES if metric in {"hamming", "jaccard"} else _DENSE_PROFILES
    slot = config_index if configs_per_query > 1 else query_index
    return profiles[slot % len(profiles)]
def _profile_top_k(profile: str, rng: random.Random) -> int:
    if profile == "wide_topk_payload":
        return rng.choice((20, 50))
    if "threshold" in profile:
        return rng.choice((3, 5, 10))
    return rng.choice((1, 3, 5, 10, 20))
def _profile_candidate_size(profile: str, top_k: int, rng: random.Random) -> int:
    sizes = (100, 250, 500, 1000, 2000)
    if profile in {"ivf_params", "product_quantized"}:
        sizes = (250, 500, 1000, 2000)
    if profile == "wide_topk_payload":
        sizes = (1000, 2000)
    return rng.choice(tuple(size for size in sizes if size > top_k))
def _random_index_config(
    target: str,
    metric: str,
    dataset: AnnDataset,
    candidate_size: int,
    profile: str,
    rng: random.Random,
) -> dict[str, object]:
    if metric in {"hamming", "jaccard"}:
        return _random_binary_index_config(target, metric, profile, rng)
    if target == "qdrant":
        kind = "hnsw" if "hnsw" in profile else "flat"
        if kind == "flat":
            return {"kind": "flat", "params": {"on_disk": rng.choice((False, True))}}
        return {
            "kind": "hnsw",
            "params": {
                "m": rng.choice((8, 16, 32)),
                "ef_construct": rng.choice((64, 128, 256)),
                "on_disk": rng.choice((False, True)),
            },
        }
    if target == "weaviate":
        if profile == "weaviate_dynamic_index":
            return {
                "kind": "dynamic",
                "params": {
                    "threshold": rng.choice((10000, 50000, 100000)),
                    "hnsw": {"ef_construction": rng.choice((64, 128, 256)), "max_connections": rng.choice((16, 32))},
                    "flat": {"vector_cache_max_objects": rng.choice((10000, 100000))},
                },
            }
        kind = "hnsw" if "hnsw" in profile else "flat"
        if kind == "flat":
            return {"kind": "flat", "params": {}}
        return {
            "kind": "hnsw",
            "params": {
                "max_connections": rng.choice((16, 32, 64)),
                "ef_construction": rng.choice((64, 128, 256)),
                "dynamic_ef": rng.choice((False, True)),
                "filter_strategy": rng.choice(("sweeping", "acorn")),
            },
        }
    if target == "milvus":
        if profile == "ivf_params":
            kind = "ivf_flat"
        elif "hnsw" in profile:
            kind = "hnsw"
        else:
            kind = "flat"
        if kind == "flat":
            return {"kind": "flat", "params": {}}
        if kind == "ivf_flat":
            return {"kind": "ivf_flat", "params": {"nlist": _bounded_choice((64, 128, 256, 1024), candidate_size, rng)}}
        return {"kind": "hnsw", "params": {"M": rng.choice((8, 16, 32)), "efConstruction": rng.choice((64, 128, 256))}}
    if target == "faiss":
        if profile == "faiss_lsh" and metric in {"l2", "ip", "cosine"}:
            return {"kind": "lsh", "params": {"nbits": rng.choice((dataset.dimensions, dataset.dimensions * 2))}}
        if profile == "ivf_params":
            kind = "ivf_flat"
        elif "hnsw" in profile:
            kind = "hnsw"
        else:
            kind = "flat"
        if kind == "flat":
            return {"kind": "flat", "params": {}}
        if kind == "ivf_flat":
            return {"kind": "ivf_flat", "params": {"nlist": _bounded_choice((32, 64, 128, 256), candidate_size, rng)}}
        return {"kind": "hnsw", "params": {"M": rng.choice((16, 32, 64)), "efConstruction": rng.choice((40, 80, 160))}}
    raise ValueError(f"unsupported target: {target}")
def _random_binary_index_config(target: str, metric: str, profile: str, rng: random.Random) -> dict[str, object]:
    if target == "faiss" and metric == "hamming":
        if profile == "binary_ivf_index":
            return {"kind": "binary_ivf", "params": {"nlist": rng.choice((32, 64, 128)), "nprobe": rng.choice((1, 4, 8))}}
        if profile == "binary_hash_index":
            return {"kind": "binary_hash", "params": {"nbits": rng.choice((16, 32, 64))}}
        if profile == "binary_multihash_index":
            return {"kind": "binary_multihash", "params": {"nhash": rng.choice((4, 8, 16)), "b": rng.choice((16, 32))}}
        kind = "binary_hnsw" if profile == "binary_index_params" else "binary_flat"
        if kind == "binary_hnsw":
            return {"kind": kind, "params": {"M": rng.choice((16, 32, 64))}}
    return {"kind": "binary_flat", "params": {}}
def _bounded_choice(values: tuple[int, ...], maximum: int, rng: random.Random) -> int:
    eligible = tuple(value for value in values if value <= maximum)
    return rng.choice(eligible or (max(1, maximum),))
def _random_query_config(
    target: str,
    metric: str,
    top_k: int,
    index_config: dict[str, object],
    profile: str,
    rng: random.Random,
) -> dict[str, object]:
    return {
        "profile": profile,
        "filter": _random_filter_config(target, profile, rng),
        "threshold": _random_threshold_config(metric, profile, rng),
        "search_params": _random_search_params(target, index_config, rng),
        "returned_fields": _random_returned_fields(rng),
        "consistency": rng.choice(("default", "strong", "eventual")) if target in {"qdrant", "weaviate"} else "default",
        "offset": 0,
    }
def _random_filter_config(target: str, profile: str, rng: random.Random) -> dict[str, object] | None:
    wants_filter = "filtered" in profile or "filter" in profile or profile == "weaviate_filter_sweep"
    if target == "faiss" or not wants_filter:
        return None
    modulo = rng.choice((2, 3, 4, 5, 8))
    value = rng.randrange(modulo)
    return {
        "field": "category",
        "op": "eq",
        "value": f"bucket_{value}",
        "assignment": {"strategy": "candidate_id_mod", "modulo": modulo, "value": value},
    }
def _random_threshold_config(metric: str, profile: str, rng: random.Random) -> dict[str, object] | None:
    if "threshold" not in profile and profile not in {"milvus_range_search"}:
        return None
    direction = "min_similarity" if metric in {"ip", "cosine", "jaccard"} else "max_distance"
    return {
        "direction": direction,
        "strategy": rng.choice(("loose_observed_rank", "median_probe", "disabled_if_not_supported")),
        "margin": rng.choice((0.0, 1e-6, 1e-4, 1e-2)),
    }
def _random_search_params(target: str, index_config: dict[str, object], rng: random.Random) -> dict[str, object]:
    kind = str(index_config["kind"])
    if target == "qdrant":
        params: dict[str, object] = {"exact": kind == "flat" and rng.random() < 0.5}
        if kind == "flat" and seed_profile(index_config) == "qdrant_indexed_only":
            params["indexed_only"] = True
        if kind == "hnsw":
            params["hnsw_ef"] = rng.choice((16, 32, 64, 128, 256))
        return params
    if target == "weaviate":
        if kind == "hnsw":
            return {"ef": rng.choice((-1, 32, 64, 128, 256))}
        return {}
    if target == "milvus":
        if seed_profile(index_config) == "milvus_range_search":
            return {"radius": rng.choice((0.1, 0.5, 1.0)), "range_filter": rng.choice((0.0, 0.01, 0.1))}
        if kind == "ivf_flat":
            return {"nprobe": rng.choice((1, 4, 8, 16, 32))}
        if kind == "hnsw":
            return {"ef": rng.choice((16, 32, 64, 128, 256))}
        return {}
    if target == "faiss":
        if kind == "lsh":
            return {}
        if kind in {"ivf_flat", "binary_ivf"}:
            return {"nprobe": rng.choice((1, 4, 8, 16, 32))}
        if kind == "hnsw":
            return {"efSearch": rng.choice((16, 32, 64, 128, 256))}
        return {}
    return {}
def _random_returned_fields(rng: random.Random) -> list[str]:
    fields = ["id"]
    if rng.random() < 0.35:
        fields.append("score")
    if rng.random() < 0.25:
        fields.append("metadata")
    if rng.random() < 0.20:
        fields.append("vector")
    return fields
def _random_quantization_config(
    target: str,
    metric: str,
    dataset: AnnDataset,
    index_config: dict[str, object],
    profile: str,
    rng: random.Random,
) -> dict[str, object]:
    if dataset.representation != "dense_float" or metric in {"hamming", "jaccard"}:
        return {"kind": "none", "params": {}}
    if profile == "baseline_flat" or profile in {"filtered_flat", "threshold_flat", "hnsw_params", "hnsw_filter_threshold", "ivf_params", "wide_topk_payload"}:
        forced_kind = "none"
    elif profile == "scalar_quantized":
        forced_kind = "scalar"
    elif profile == "product_quantized":
        forced_kind = "product"
    else:
        forced_kind = None
    if target == "faiss":
        choices = ("none", "scalar", "product")
    elif target == "qdrant":
        choices = ("none", "scalar", "product", "binary")
    elif target == "weaviate":
        choices = ("none", "scalar", "product", "binary", "rq")
    elif target == "milvus":
        choices = ("none", "scalar", "product")
    else:
        choices = ("none",)
    kind = forced_kind if forced_kind in choices else rng.choice(choices)
    if kind == "none":
        return {"kind": "none", "params": {}}
    if kind == "scalar":
        return {
            "kind": "scalar",
            "params": {
                "bits": 8 if target == "milvus" else rng.choice((4, 8)),
                "always_ram": rng.choice((False, True)),
                "rescore": rng.choice((False, True)),
                "oversampling": rng.choice((1.0, 1.5, 2.0, 4.0)),
                "ignore": profile == "qdrant_quantization_ignore",
            },
        }
    if kind == "product":
        return {
            "kind": "product",
            "params": {
                "segments": _pq_segments(dataset.dimensions, rng),
                "nbits": rng.choice((4, 8)),
                "rescore": rng.choice((False, True)),
                "oversampling": rng.choice((1.0, 2.0, 4.0)),
                "ignore": profile == "qdrant_quantization_ignore",
            },
        }
    if kind == "binary":
        return {"kind": "binary", "params": {"always_ram": rng.choice((False, True))}}
    if kind == "rq":
        return {"kind": "rq", "params": {"bits": rng.choice((1, 8)), "rescore_limit": rng.choice((50, 100, 200))}}
    return {"kind": "none", "params": {}}
def _pq_segments(dimension: int, rng: random.Random) -> int:
    divisors = [value for value in (1, 2, 4, 8, 16, 32, 64) if value <= dimension and dimension % value == 0]
    return rng.choice(divisors or (1,))
def seed_profile(index_config: dict[str, object]) -> str:
    return str(index_config.get("profile", ""))
def _covered_capabilities(
    target: str,
    metric: str,
    index_config: dict[str, object],
    query_config: dict[str, object],
    quantization_config: dict[str, object],
) -> dict[str, list[str]]:
    supported = {
        "index": set(capability_names(target, metric, "index")),
        "query": set(capability_names(target, metric, "query")),
        "quantization": set(capability_names(target, metric, "quantization")),
    }
    index = _capability_index_name(target, str(index_config.get("kind")))
    quantization = str(quantization_config.get("kind"))
    query = []
    if query_config.get("filter") is not None:
        query.append("where_filter" if target == "weaviate" else "scalar_filter" if target == "milvus" else "filter")
    if query_config.get("threshold") is not None:
        query.append("score_threshold")
        if target == "milvus":
            query.append("range_search")
    if query_config.get("search_params"):
        query.append("search_params")
    return {
        "index": sorted({index} & supported["index"]),
        "query": sorted(set(query) & supported["query"]),
        "quantization": sorted({_capability_quantization_name(target, quantization)} & supported["quantization"]),
    }
def _capability_quantization_name(target: str, kind: str) -> str:
    if target == "weaviate":
        return {"scalar": "sq", "product": "pq", "binary": "bq"}.get(kind, kind)
    return kind
def _capability_index_name(target: str, kind: str) -> str:
    if target == "faiss" and kind.startswith("binary_"):
        return "binary"
    return kind
def _stable_u32(value: str) -> int:
    digest = hashlib.blake2s(value.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")
