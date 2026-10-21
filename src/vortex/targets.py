from __future__ import annotations

from dataclasses import dataclass

from vortex.datasets import metric_data_unit_counts


@dataclass(frozen=True)
class TargetSpec:
    name: str
    category: str
    version: str
    metrics: tuple[str, ...]


_TARGETS: tuple[TargetSpec, ...] = (
    TargetSpec("qdrant", "native", "1.17.1", ("l1", "l2", "cosine", "ip")),
    TargetSpec("weaviate", "native", "1.36.2", ("l1", "l2", "cosine", "ip", "hamming")),
    TargetSpec("milvus", "native", "2.6.20", ("l2", "ip", "cosine", "hamming", "jaccard")),
    TargetSpec("faiss", "library", "1.14.2", ("l1", "l2", "ip", "cosine", "hamming", "jaccard")),
)


def get_targets() -> tuple[TargetSpec, ...]:
    return _TARGETS


def get_target(name: str) -> TargetSpec:
    normalized = name.lower()
    for target in _TARGETS:
        if target.name == normalized:
            return target
    raise ValueError(f"unknown target: {name}")


def distributed_seed_counts() -> dict[str, dict[str, int]]:
    counts = metric_data_unit_counts()
    return {
        target.name: {metric: counts[metric] for metric in target.metrics}
        for target in _TARGETS
    }


def total_distributed_seed_count() -> int:
    return sum(
        metric_count
        for target_counts in distributed_seed_counts().values()
        for metric_count in target_counts.values()
    )
