from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnnDataset:
    name: str
    metric: str
    representation: str
    dimensions: int
    data_count: int
    query_count: int


_ANN_DATASETS: tuple[AnnDataset, ...] = (
    AnnDataset("glove-25-angular", "cosine", "dense_float", 25, 1_180_000, 10_000),
    AnnDataset("glove-100-angular", "cosine", "dense_float", 100, 1_180_000, 10_000),
    AnnDataset("nytimes-256-angular", "cosine", "dense_float", 256, 290_000, 10_000),
    AnnDataset("sift-128-euclidean", "l2", "dense_float", 128, 1_000_000, 10_000),
    AnnDataset("gist-960-euclidean", "l2", "dense_float", 960, 1_000_000, 1_000),
    AnnDataset("fashion-mnist-784-euclidean", "l2", "dense_float", 784, 60_000, 10_000),
    AnnDataset("sift-256-hamming", "hamming", "dense_bit", 256, 1_000_000, 1_000),
    AnnDataset("word2bits-800-hamming", "hamming", "dense_bit", 800, 399_000, 1_000),
    AnnDataset("kosarak-jaccard", "jaccard", "sparse_bit", 27_983, 75_000, 500),
    AnnDataset("lastfm-64-dot", "ip", "dense_float", 65, 292_000, 50_000),
)


def get_ann_datasets() -> tuple[AnnDataset, ...]:
    return _ANN_DATASETS


def datasets_for_metric(metric: str) -> tuple[AnnDataset, ...]:
    normalized = metric.lower()
    if normalized == "l1":
        return tuple(dataset for dataset in _ANN_DATASETS if dataset.metric == "l2")
    return tuple(dataset for dataset in _ANN_DATASETS if dataset.metric == normalized)


def metric_data_unit_counts() -> dict[str, int]:
    metrics = ("cosine", "l2", "l1", "hamming", "jaccard", "ip")
    return {
        metric: sum(dataset.query_count for dataset in datasets_for_metric(metric))
        for metric in metrics
    }
