from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from vortex.hdf5_loader import AnnHdf5Dataset
from vortex.metrics import ranking_key
from vortex.seeds import SeedRecord


@dataclass(frozen=True)
class MaterializedSeed:
    seed_id: str
    target: str
    metric: str
    dataset: str
    query_index: int
    top_k: int
    vector_dimension: int
    query_vector: list[float]
    candidate_ids: list[int]
    candidate_vectors: list[list[float]]
    index_config: dict[str, object]
    query_config: dict[str, object]
    quantization_config: dict[str, object]
    candidate_payloads: list[dict[str, object]] = field(default_factory=list)


def materialize_seed(
    record: SeedRecord,
    raw_dir: Path,
    candidate_count: int | None = None,
) -> MaterializedSeed:
    if record.vector_representation not in {"dense_float", "dense_bit", "sparse_bit"}:
        raise ValueError(f"unsupported vector representation: {record.vector_representation}")
    dataset = AnnHdf5Dataset(raw_dir / f"{record.dataset}.hdf5")
    sample_size = candidate_count or int(record.candidate_sample["size"])
    candidate_ids = _candidate_ids(dataset, record.query_index, sample_size, int(record.candidate_sample["seed"]))
    query_vector = dataset.get_query(record.query_index)
    candidate_vectors = dataset.get_train(candidate_ids)
    candidate_payloads = _candidate_payloads(candidate_ids, record.query_config)
    query_config = _resolved_query_config(
        record.query_config,
        record.metric,
        query_vector,
        candidate_ids,
        candidate_vectors,
        candidate_payloads,
        record.top_k,
    )
    return MaterializedSeed(
        seed_id=record.seed_id,
        target=record.target,
        metric=record.metric,
        dataset=record.dataset,
        query_index=record.query_index,
        top_k=record.top_k,
        vector_dimension=dataset.dimension(),
        query_vector=query_vector,
        candidate_ids=candidate_ids,
        candidate_vectors=candidate_vectors,
        index_config=record.index_config,
        query_config=query_config,
        quantization_config=record.quantization_config,
        candidate_payloads=candidate_payloads,
    )


def _candidate_ids(dataset: AnnHdf5Dataset, query_index: int, sample_size: int, seed: int) -> list[int]:
    if sample_size <= 0:
        raise ValueError("candidate sample size must be positive")
    neighbor_ids = dataset.get_neighbor_ids(query_index, min(sample_size, 100))
    selected = []
    seen = set()
    for candidate_id in neighbor_ids:
        if candidate_id not in seen:
            selected.append(candidate_id)
            seen.add(candidate_id)
        if len(selected) == sample_size:
            return selected

    rng = random.Random(seed)
    train_count = dataset.train_count()
    while len(selected) < sample_size and len(seen) < train_count:
        candidate_id = rng.randrange(train_count)
        if candidate_id not in seen:
            selected.append(candidate_id)
            seen.add(candidate_id)
    if len(selected) < sample_size:
        raise ValueError(f"requested {sample_size} candidates, but dataset only has {len(selected)} unique vectors")
    return selected


def _candidate_payloads(candidate_ids: list[int], query_config: dict[str, object]) -> list[dict[str, object]]:
    filter_config = query_config.get("filter")
    assignment = filter_config.get("assignment") if isinstance(filter_config, dict) else None
    modulo = int(assignment.get("modulo", 4)) if isinstance(assignment, dict) else 4
    return [
        {
            "category": f"bucket_{int(candidate_id) % modulo}",
            "parity": "even" if int(candidate_id) % 2 == 0 else "odd",
            "source_id": int(candidate_id),
        }
        for candidate_id in candidate_ids
    ]


def _resolved_query_config(
    query_config: dict[str, object],
    metric: str,
    query_vector: list[float],
    candidate_ids: list[int],
    candidate_vectors: list[list[float]],
    candidate_payloads: list[dict[str, object]],
    top_k: int,
) -> dict[str, object]:
    resolved = dict(query_config)
    threshold = resolved.get("threshold")
    if not isinstance(threshold, dict) or "value" in threshold:
        return resolved

    scored = []
    for candidate_id, vector, payload in zip(candidate_ids, candidate_vectors, candidate_payloads):
        if _matches_filter(payload, resolved.get("filter")):
            try:
                scored.append((ranking_key(metric, query_vector, vector), int(candidate_id)))
            except ValueError:
                continue
    if len(scored) < top_k:
        return resolved

    scored.sort(key=lambda item: (-item[0], item[1]))
    strategy = threshold.get("strategy")
    if strategy == "median_probe":
        key = scored[len(scored) // 2][0]
    else:
        key = scored[min(top_k - 1, len(scored) - 1)][0]
    margin = float(threshold.get("margin", 0.0))
    value = key - margin if threshold.get("direction") == "min_similarity" else -key + margin
    updated_threshold = dict(threshold)
    updated_threshold["value"] = float(value)
    resolved["threshold"] = updated_threshold
    return resolved


def _matches_filter(payload: dict[str, object], filter_config: object) -> bool:
    if not isinstance(filter_config, dict):
        return True
    if filter_config.get("field") != "category" or filter_config.get("op") != "eq":
        return True
    return str(payload.get("category")) == str(filter_config["value"])
