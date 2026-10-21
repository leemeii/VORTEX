from __future__ import annotations

from dataclasses import asdict, dataclass

from vortex.rpvt.instances import RPVTInstanceSpec, specs_for
from vortex.rpvt.parameter_grid import RPVTParameterPoint, parameter_grid_for_spec


@dataclass(frozen=True)
class RPVTStressSuite:
    target: str
    metric: str
    suite_id: str
    priority: int
    purpose: str
    constructions: tuple[str, ...]
    parameter_points: tuple[RPVTParameterPoint, ...]
    tags: tuple[str, ...]


def stress_suites_for(target: str, metric: str) -> tuple[RPVTStressSuite, ...]:
    specs = specs_for(target, metric)
    return tuple(_suite(target, metric, priority, group) for priority, group in enumerate(_group_specs(specs), start=1))


def all_stress_suites() -> tuple[RPVTStressSuite, ...]:
    targets = {
        "qdrant": ("l1", "l2", "cosine", "ip"),
        "weaviate": ("l1", "l2", "cosine", "ip", "hamming"),
        "milvus": ("l2", "ip", "cosine", "hamming", "jaccard"),
        "faiss": ("l1", "l2", "ip", "cosine", "hamming", "jaccard"),
    }
    suites = []
    for target, metrics in targets.items():
        for metric in metrics:
            suites.extend(stress_suites_for(target, metric))
    return tuple(suites)


def stress_suite_payload() -> list[dict[str, object]]:
    payload = []
    for suite in all_stress_suites():
        item = asdict(suite)
        item["parameter_points"] = [asdict(point) for point in suite.parameter_points]
        payload.append(item)
    return payload


def _group_specs(specs: tuple[RPVTInstanceSpec, ...]) -> tuple[tuple[RPVTInstanceSpec, ...], ...]:
    by_purpose: dict[str, list[RPVTInstanceSpec]] = {}
    for spec in specs:
        by_purpose.setdefault(_purpose(spec), []).append(spec)
    return tuple(tuple(by_purpose[key]) for key in sorted(by_purpose))


def _suite(target: str, metric: str, priority: int, specs: tuple[RPVTInstanceSpec, ...]) -> RPVTStressSuite:
    purpose = _purpose(specs[0])
    points = []
    tags = []
    for spec in specs:
        points.extend(parameter_grid_for_spec(spec, limit=4))
        tags.extend(spec.stress_tags)
    return RPVTStressSuite(
        target=target,
        metric=metric,
        suite_id=f"{target}-{metric}-{purpose}",
        priority=priority,
        purpose=purpose,
        constructions=tuple(spec.construction for spec in specs),
        parameter_points=tuple(points),
        tags=tuple(sorted(set(tags))),
    )


def _purpose(spec: RPVTInstanceSpec) -> str:
    if "dimension_change" in spec.stress_tags:
        return "dimension_change"
    if "matrix_kernel" in spec.stress_tags:
        return "matrix_kernel"
    if "precision" in spec.stress_tags:
        return "precision"
    if "rounding" in spec.stress_tags:
        return "rounding"
    if "binary_index" in spec.stress_tags:
        return "binary_set_index"
    if spec.family in {"affine", "ip_scaling", "cosine_scaling"}:
        return "scaling"
    return spec.family
