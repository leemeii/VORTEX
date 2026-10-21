from __future__ import annotations

from collections import Counter
from typing import Iterable

from vortex.rpvt.parameter_grid import RPVTParameterPoint, parameter_grid_for


def balanced_parameter_sample(target: str, metric: str, per_family: int = 4) -> tuple[RPVTParameterPoint, ...]:
    if per_family <= 0:
        raise ValueError("per_family must be positive")
    selected = []
    counts: Counter[str] = Counter()
    for point in _stable_points(target, metric):
        family = _family_tag(point)
        if counts[family] >= per_family:
            continue
        selected.append(point)
        counts[family] += 1
    return tuple(selected)


def stress_tag_sample(target: str, metric: str, tag: str, limit: int | None = None) -> tuple[RPVTParameterPoint, ...]:
    selected = [point for point in _stable_points(target, metric) if tag in point.tags]
    return tuple(selected if limit is None else selected[:limit])


def tiered_parameter_sample(target: str, metric: str) -> dict[str, tuple[RPVTParameterPoint, ...]]:
    return {
        "quick": balanced_parameter_sample(target, metric, per_family=1),
        "default": balanced_parameter_sample(target, metric, per_family=4),
        "stress": tuple(_stable_points(target, metric)),
        "dimension_change": stress_tag_sample(target, metric, "dimension_change"),
        "matrix_kernel": stress_tag_sample(target, metric, "matrix_kernel"),
    }


def sample_summary(points: Iterable[RPVTParameterPoint]) -> dict[str, object]:
    total = 0
    by_family: Counter[str] = Counter()
    by_construction: Counter[str] = Counter()
    by_tag: Counter[str] = Counter()
    for point in points:
        total += 1
        by_family[_family_tag(point)] += 1
        by_construction[point.construction] += 1
        for tag in point.tags:
            by_tag[tag] += 1
    return {
        "total": total,
        "by_family": dict(sorted(by_family.items())),
        "by_construction": dict(sorted(by_construction.items())),
        "by_tag": dict(sorted(by_tag.items())),
    }


def _stable_points(target: str, metric: str) -> tuple[RPVTParameterPoint, ...]:
    points = parameter_grid_for(target, metric, limit_per_spec=16)
    return tuple(sorted(points, key=lambda point: (point.construction, tuple(sorted(point.parameters.items())))))


def _family_tag(point: RPVTParameterPoint) -> str:
    return point.tags[0] if point.tags else "unknown"
