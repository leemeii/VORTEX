from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.datasets import AnnDataset, datasets_for_metric, get_ann_datasets


@dataclass(frozen=True)
class DataUnitProfile:
    metric: str
    dataset: str
    representation: str
    dimension: int
    data_count: int
    query_count: int
    candidate_sampling: tuple[str, ...]
    domain_constraints: tuple[str, ...]
    tie_risk: str


@dataclass(frozen=True)
class CandidateSamplingPlan:
    strategy: str
    neighbor_prefix: int
    random_fill: int
    min_candidates: int
    max_candidates: int
    deterministic: bool


def data_unit_profiles() -> tuple[DataUnitProfile, ...]:
    profiles = []
    for dataset in get_ann_datasets():
        metrics = ("l1", "l2") if dataset.metric == "l2" else (dataset.metric,)
        for metric in metrics:
            profiles.append(
                DataUnitProfile(
                    metric=metric,
                    dataset=dataset.name,
                    representation=dataset.representation,
                    dimension=dataset.dimensions,
                    data_count=dataset.data_count,
                    query_count=dataset.query_count,
                    candidate_sampling=_sampling_strategies(metric, dataset),
                    domain_constraints=_domain_constraints(metric, dataset),
                    tie_risk=_tie_risk(metric, dataset),
                )
            )
    return tuple(profiles)


def sampling_plan(metric: str, candidate_count: int, top_k: int) -> CandidateSamplingPlan:
    if candidate_count <= top_k:
        raise ValueError("candidate_count must exceed top_k")
    neighbor_prefix = min(candidate_count, max(top_k + 1, 100))
    return CandidateSamplingPlan(
        strategy="deterministic_mixed_neighbors_random",
        neighbor_prefix=neighbor_prefix,
        random_fill=max(0, candidate_count - neighbor_prefix),
        min_candidates=top_k + 1,
        max_candidates=candidate_count,
        deterministic=True,
    )


def write_data_unit_catalog(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(profile) for profile in data_unit_profiles()]
    (output_dir / "data_unit_profiles.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def profiles_for_metric(metric: str) -> tuple[DataUnitProfile, ...]:
    return tuple(profile for profile in data_unit_profiles() if profile.metric == metric)


def datasets_reused_for_l1() -> tuple[str, ...]:
    return tuple(dataset.name for dataset in datasets_for_metric("l1"))


def _sampling_strategies(metric: str, dataset: AnnDataset) -> tuple[str, ...]:
    strategies = ["ann_neighbors_first", "seeded_random_fill", "topk_boundary_guard"]
    if dataset.query_count >= 10000:
        strategies.append("large_query_sweep")
    if metric in {"hamming", "jaccard"}:
        strategies.append("binary_sparse_domain_guard")
    if metric in {"ip", "cosine"}:
        strategies.append("nonzero_norm_guard")
    return tuple(strategies)


def _domain_constraints(metric: str, dataset: AnnDataset) -> tuple[str, ...]:
    constraints = ["finite_identifier_set", "candidate_count_ge_topk_plus_one"]
    if dataset.representation == "dense_float":
        constraints.append("finite_float_values")
    if metric == "cosine":
        constraints.extend(["nonzero_query", "nonzero_data_vectors"])
    if metric == "hamming":
        constraints.extend(["bit_values", "equal_bit_length"])
    if metric == "jaccard":
        constraints.extend(["set_elements_in_universe", "nonempty_union"])
    if metric == "ip":
        constraints.append("finite_dot_product")
    return tuple(constraints)


def _tie_risk(metric: str, dataset: AnnDataset) -> str:
    if metric in {"hamming", "jaccard"}:
        return "high_discrete_metric"
    if dataset.dimensions <= 32:
        return "medium_low_dimension"
    if metric == "ip":
        return "medium_score_clustering"
    return "low_continuous_metric"
