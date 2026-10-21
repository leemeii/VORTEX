from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable

from vortex.rpvt.instances import RPVTInstanceSpec, specs_for


@dataclass(frozen=True)
class RPVTParameterPoint:
    target: str
    metric: str
    construction: str
    parameters: dict[str, object]
    tags: tuple[str, ...]


def parameter_grid_for_spec(spec: RPVTInstanceSpec, limit: int | None = None) -> tuple[RPVTParameterPoint, ...]:
    if not spec.parameter_domains:
        return (
            RPVTParameterPoint(
                target=spec.target,
                metric=spec.metric,
                construction=spec.construction,
                parameters={},
                tags=spec.stress_tags,
            ),
        )
    keys = tuple(spec.parameter_domains)
    values = tuple(spec.parameter_domains[key] for key in keys)
    points = []
    for index, combination in enumerate(itertools.product(*values)):
        if limit is not None and index >= limit:
            break
        points.append(
            RPVTParameterPoint(
                target=spec.target,
                metric=spec.metric,
                construction=spec.construction,
                parameters=dict(zip(keys, combination)),
                tags=_point_tags(spec, dict(zip(keys, combination))),
            )
        )
    return tuple(points)


def parameter_grid_for(target: str, metric: str, limit_per_spec: int | None = 8) -> tuple[RPVTParameterPoint, ...]:
    points = []
    for spec in specs_for(target, metric):
        points.extend(parameter_grid_for_spec(spec, limit=limit_per_spec))
    return tuple(points)


def framework_scale_parameter_grid(limit_per_spec: int | None = 8) -> tuple[RPVTParameterPoint, ...]:
    targets = {
        "qdrant": ("l1", "l2", "cosine", "ip"),
        "weaviate": ("l1", "l2", "cosine", "ip", "hamming"),
        "milvus": ("l2", "ip", "cosine", "hamming", "jaccard"),
        "faiss": ("l1", "l2", "ip", "cosine", "hamming", "jaccard"),
    }
    points = []
    for target, metrics in targets.items():
        for metric in metrics:
            points.extend(parameter_grid_for(target, metric, limit_per_spec=limit_per_spec))
    return tuple(points)


def representative_parameter_points(points: Iterable[RPVTParameterPoint]) -> tuple[RPVTParameterPoint, ...]:
    selected = {}
    for point in points:
        key = (point.target, point.metric, point.construction)
        selected.setdefault(key, point)
    return tuple(selected[key] for key in sorted(selected))


def summarize_parameter_grid(points: Iterable[RPVTParameterPoint]) -> dict[str, object]:
    counts_by_metric: dict[str, int] = {}
    counts_by_construction: dict[str, int] = {}
    counts_by_tag: dict[str, int] = {}
    total = 0
    for point in points:
        total += 1
        counts_by_metric[point.metric] = counts_by_metric.get(point.metric, 0) + 1
        counts_by_construction[point.construction] = counts_by_construction.get(point.construction, 0) + 1
        for tag in point.tags:
            counts_by_tag[tag] = counts_by_tag.get(tag, 0) + 1
    return {
        "total": total,
        "by_metric": dict(sorted(counts_by_metric.items())),
        "by_construction": dict(sorted(counts_by_construction.items())),
        "by_tag": dict(sorted(counts_by_tag.items())),
    }


def _point_tags(spec: RPVTInstanceSpec, parameters: dict[str, object]) -> tuple[str, ...]:
    tags = list(spec.stress_tags)
    for key, value in parameters.items():
        if key in {"scale", "translation_magnitude"}:
            tags.append(f"{key}:{value}")
        elif key in {"appended_dimensions", "appended_value"}:
            tags.append(f"{key}:{value}")
        elif key.endswith("strategy"):
            tags.append(f"{key}:{value}")
        elif key == "angle":
            tags.append(f"rotation:{value}")
    return tuple(dict.fromkeys(tags))
