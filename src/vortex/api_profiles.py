from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ApiProfile:
    target: str
    metric: str
    profile_id: str
    index_config: dict[str, object]
    query_config: dict[str, object]
    quantization_config: dict[str, object]
    capability_tags: tuple[str, ...]
    executable: bool


def api_profiles_for(target: str, metric: str) -> tuple[ApiProfile, ...]:
    target = target.lower()
    metric = metric.lower()
    if target == "qdrant":
        return _qdrant_profiles(metric)
    if target == "weaviate":
        return _weaviate_profiles(metric)
    if target == "milvus":
        return _milvus_profiles(metric)
    if target == "faiss":
        return _faiss_profiles(metric)
    raise ValueError(f"unknown target: {target}")


def all_api_profiles() -> tuple[ApiProfile, ...]:
    targets = {
        "qdrant": ("l1", "l2", "cosine", "ip"),
        "weaviate": ("l1", "l2", "cosine", "ip", "hamming"),
        "milvus": ("l2", "ip", "cosine", "hamming", "jaccard"),
        "faiss": ("l1", "l2", "ip", "cosine", "hamming", "jaccard"),
    }
    profiles = []
    for target, metrics in targets.items():
        for metric in metrics:
            profiles.extend(api_profiles_for(target, metric))
    return tuple(profiles)


def write_api_profile_catalog(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(profile) for profile in all_api_profiles()]
    (output_dir / "api_profiles.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _qdrant_profiles(metric: str) -> tuple[ApiProfile, ...]:
    if metric not in {"l1", "l2", "cosine", "ip"}:
        return ()
    index_profiles = [
        ("flat_memory", {"kind": "flat", "params": {"on_disk": False}}, ("index:flat",)),
        ("flat_disk", {"kind": "flat", "params": {"on_disk": True}}, ("index:flat", "index:on_disk")),
        ("hnsw_small", {"kind": "hnsw", "params": {"m": 8, "ef_construct": 64, "on_disk": False}}, ("index:hnsw",)),
        ("hnsw_large", {"kind": "hnsw", "params": {"m": 32, "ef_construct": 256, "on_disk": True}}, ("index:hnsw", "index:on_disk")),
    ]
    query_profiles = [
        ("plain", {"filter": None, "threshold": None, "search_params": {"exact": False}, "returned_fields": ["id"]}, ("query:plain",)),
        ("exact", {"filter": None, "threshold": None, "search_params": {"exact": True}, "returned_fields": ["id"]}, ("query:exact",)),
        ("hnsw_ef", {"filter": None, "threshold": None, "search_params": {"exact": False, "hnsw_ef": 256}, "returned_fields": ["id", "score"]}, ("query:hnsw_ef",)),
        ("indexed_only", {"filter": None, "threshold": None, "search_params": {"exact": False, "indexed_only": True}, "returned_fields": ["id"]}, ("query:indexed_only",)),
        ("filter", {"filter": _category_filter(4, 1), "threshold": None, "search_params": {"exact": False}, "returned_fields": ["id", "metadata"]}, ("query:filter",)),
        ("threshold", {"filter": None, "threshold": _threshold(metric), "search_params": {"exact": False}, "returned_fields": ["id", "score"]}, ("query:threshold",)),
        ("filter_threshold", {"filter": _category_filter(8, 3), "threshold": _threshold(metric), "search_params": {"exact": False, "hnsw_ef": 128}, "returned_fields": ["id", "score", "metadata"]}, ("query:filter", "query:threshold")),
    ]
    quant_profiles = [
        ("none", {"kind": "none", "params": {}}, ("quant:none",)),
        ("scalar_rescore", {"kind": "scalar", "params": {"bits": 8, "always_ram": True, "rescore": True, "oversampling": 2.0, "ignore": False}}, ("quant:scalar", "quant:rescore")),
        ("scalar_ignore", {"kind": "scalar", "params": {"bits": 8, "always_ram": False, "rescore": False, "oversampling": 1.0, "ignore": True}}, ("quant:scalar", "quant:ignore")),
        ("product_rescore", {"kind": "product", "params": {"segments": 4, "nbits": 8, "always_ram": False, "rescore": True, "oversampling": 4.0, "ignore": False}}, ("quant:product", "quant:rescore")),
        ("binary", {"kind": "binary", "params": {"always_ram": False, "rescore": True, "oversampling": 2.0, "ignore": False}}, ("quant:binary",)),
    ]
    return tuple(_combine("qdrant", metric, index_profiles, query_profiles, quant_profiles))


def _weaviate_profiles(metric: str) -> tuple[ApiProfile, ...]:
    if metric not in {"l1", "l2", "cosine", "ip", "hamming"}:
        return ()
    index_profiles = [
        ("flat", {"kind": "flat", "params": {"vector_cache_max_objects": 100000}}, ("index:flat",)),
        ("hnsw_sweep", {"kind": "hnsw", "params": {"max_connections": 16, "ef_construction": 64, "dynamic_ef": False, "filter_strategy": "sweeping"}}, ("index:hnsw", "filter_strategy:sweeping")),
        ("hnsw_acorn", {"kind": "hnsw", "params": {"max_connections": 64, "ef_construction": 256, "dynamic_ef": True, "filter_strategy": "acorn"}}, ("index:hnsw", "filter_strategy:acorn")),
        ("dynamic", {"kind": "dynamic", "params": {"threshold": 50000, "hnsw": {"ef_construction": 128, "max_connections": 32}, "flat": {"vector_cache_max_objects": 50000}}}, ("index:dynamic",)),
    ]
    query_profiles = [
        ("plain", {"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]}, ("query:plain",)),
        ("ef", {"filter": None, "threshold": None, "search_params": {"ef": 128}, "returned_fields": ["id", "score"]}, ("query:ef",)),
        ("filter", {"filter": _category_filter(5, 2), "threshold": None, "search_params": {"ef": 64}, "returned_fields": ["id", "metadata"]}, ("query:filter",)),
        ("threshold", {"filter": None, "threshold": _threshold(metric), "search_params": {"ef": 64}, "returned_fields": ["id", "score"]}, ("query:threshold",)),
    ]
    quant_profiles = [("none", {"kind": "none", "params": {}}, ("quant:none",))]
    if metric != "hamming":
        quant_profiles.extend(
            [
                ("sq", {"kind": "scalar", "params": {"rescore_limit": 50, "training_limit": 100000}}, ("quant:sq",)),
                ("pq", {"kind": "product", "params": {"segments": 4, "nbits": 8, "training_limit": 100000}}, ("quant:pq",)),
                ("bq", {"kind": "binary", "params": {"rescore_limit": 100}}, ("quant:bq",)),
                ("rq", {"kind": "rq", "params": {"bits": 8, "rescore_limit": 100}}, ("quant:rq",)),
            ]
        )
    return tuple(_combine("weaviate", metric, index_profiles, query_profiles, quant_profiles))


def _milvus_profiles(metric: str) -> tuple[ApiProfile, ...]:
    if metric in {"hamming", "jaccard"}:
        index_profiles = [("binary_flat", {"kind": "binary_flat", "params": {}}, ("index:binary_flat",))]
        query_profiles = [
            ("plain", {"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]}, ("query:plain",)),
            ("filter", {"filter": _category_filter(4, 0), "threshold": None, "search_params": {}, "returned_fields": ["id", "metadata"]}, ("query:filter",)),
        ]
        quant_profiles = [("none", {"kind": "none", "params": {}}, ("quant:none",))]
        return tuple(_combine("milvus", metric, index_profiles, query_profiles, quant_profiles))
    index_profiles = [
        ("flat", {"kind": "flat", "params": {}}, ("index:flat",)),
        ("hnsw", {"kind": "hnsw", "params": {"M": 16, "efConstruction": 128}}, ("index:hnsw",)),
        ("ivf_flat", {"kind": "ivf_flat", "params": {"nlist": 128}}, ("index:ivf_flat",)),
    ]
    query_profiles = [
        ("plain", {"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]}, ("query:plain",)),
        ("hnsw_ef", {"filter": None, "threshold": None, "search_params": {"ef": 128}, "returned_fields": ["id"]}, ("query:ef",)),
        ("ivf_nprobe", {"filter": None, "threshold": None, "search_params": {"nprobe": 16}, "returned_fields": ["id"]}, ("query:nprobe",)),
        ("filter", {"filter": _category_filter(4, 1), "threshold": None, "search_params": {}, "returned_fields": ["id", "metadata"]}, ("query:filter",)),
        ("range", {"filter": None, "threshold": _threshold(metric), "search_params": {"radius": 1.0, "range_filter": 0.1}, "returned_fields": ["id", "score"]}, ("query:range",)),
    ]
    quant_profiles = [
        ("none", {"kind": "none", "params": {}}, ("quant:none",)),
        ("sq8", {"kind": "scalar", "params": {"bits": 8}}, ("quant:ivf_sq8",)),
        ("pq", {"kind": "product", "params": {"segments": 4, "nbits": 8}}, ("quant:ivf_pq",)),
    ]
    return tuple(_combine("milvus", metric, index_profiles, query_profiles, quant_profiles))


def _faiss_profiles(metric: str) -> tuple[ApiProfile, ...]:
    if metric == "hamming":
        index_profiles = [
            ("binary_flat", {"kind": "binary_flat", "params": {}}, ("index:binary_flat",)),
            ("binary_hnsw", {"kind": "binary_hnsw", "params": {"M": 32}}, ("index:binary_hnsw",)),
            ("binary_ivf", {"kind": "binary_ivf", "params": {"nlist": 64}}, ("index:binary_ivf",)),
            ("binary_hash", {"kind": "binary_hash", "params": {"nbits": 32}}, ("index:binary_hash",)),
            ("binary_multihash", {"kind": "binary_multihash", "params": {"nhash": 8, "b": 32}}, ("index:binary_multihash",)),
        ]
        query_profiles = [
            ("plain", {"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]}, ("query:plain",)),
            ("nprobe", {"filter": None, "threshold": None, "search_params": {"nprobe": 8}, "returned_fields": ["id"]}, ("query:nprobe",)),
        ]
        quant_profiles = [("none", {"kind": "none", "params": {}}, ("quant:none",))]
        return tuple(_combine("faiss", metric, index_profiles, query_profiles, quant_profiles))
    if metric == "jaccard":
        return (
            ApiProfile(
                target="faiss",
                metric=metric,
                profile_id="faiss-jaccard-python-compatible",
                index_config={"kind": "binary_flat", "params": {}},
                query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
                quantization_config={"kind": "none", "params": {}},
                capability_tags=("index:jaccard_python", "query:plain", "quant:none"),
                executable=True,
            ),
        )
    index_profiles = [
        ("flat", {"kind": "flat", "params": {}}, ("index:flat",)),
        ("hnsw", {"kind": "hnsw", "params": {"M": 32}}, ("index:hnsw",)),
        ("ivf_flat", {"kind": "ivf_flat", "params": {"nlist": 128}}, ("index:ivf_flat",)),
        ("lsh", {"kind": "lsh", "params": {"nbits": 128}}, ("index:lsh",)),
    ]
    query_profiles = [
        ("plain", {"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]}, ("query:plain",)),
        ("nprobe", {"filter": None, "threshold": None, "search_params": {"nprobe": 16}, "returned_fields": ["id"]}, ("query:nprobe",)),
        ("ef", {"filter": None, "threshold": None, "search_params": {"efSearch": 128}, "returned_fields": ["id"]}, ("query:efSearch",)),
    ]
    quant_profiles = [
        ("none", {"kind": "none", "params": {}}, ("quant:none",)),
        ("sq8", {"kind": "scalar", "params": {"bits": 8}}, ("quant:sq8",)),
        ("sq4", {"kind": "scalar", "params": {"bits": 4}}, ("quant:sq4",)),
    ]
    if metric in {"l2", "ip"}:
        quant_profiles.append(("pq", {"kind": "product", "params": {"segments": 4, "nbits": 8}}, ("quant:pq",)))
    return tuple(_combine("faiss", metric, index_profiles, query_profiles, quant_profiles))


def _combine(target, metric, index_profiles, query_profiles, quant_profiles):
    for (index_name, index_config, index_tags), (query_name, query_config, query_tags), (
        quant_name,
        quant_config,
        quant_tags,
    ) in itertools.product(index_profiles, query_profiles, quant_profiles):
        profile_id = f"{target}-{metric}-{index_name}-{query_name}-{quant_name}"
        executable = _executable_combination(target, metric, index_config, query_config, quant_config)
        yield ApiProfile(
            target=target,
            metric=metric,
            profile_id=profile_id,
            index_config=index_config,
            query_config=query_config,
            quantization_config=quant_config,
            capability_tags=tuple(index_tags + query_tags + quant_tags),
            executable=executable,
        )


def _executable_combination(target: str, metric: str, index_config, query_config, quantization_config) -> bool:
    index_kind = index_config.get("kind")
    quant_kind = quantization_config.get("kind")
    if target == "qdrant" and index_kind == "flat" and query_config.get("search_params", {}).get("hnsw_ef"):
        return False
    if target == "milvus" and quant_kind in {"scalar", "product"} and index_kind == "hnsw":
        return False
    if target == "faiss" and quant_kind == "product" and metric not in {"l2", "ip"}:
        return False
    if metric in {"hamming", "jaccard"} and quant_kind != "none":
        return False
    return True


def _category_filter(modulo: int, value: int) -> dict[str, object]:
    return {
        "field": "category",
        "op": "eq",
        "value": f"bucket_{value}",
        "assignment": {"strategy": "candidate_id_mod", "modulo": modulo, "value": value},
    }


def _threshold(metric: str) -> dict[str, object]:
    return {
        "direction": "min_similarity" if metric in {"ip", "cosine", "jaccard"} else "max_distance",
        "strategy": "loose_observed_rank",
        "margin": 1e-6,
    }
