from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from vortex.materialize import MaterializedSeed
from vortex.rpvt.instances import specs_for
from vortex.rpvt.parameter_grid import (
    parameter_grid_for,
    representative_parameter_points,
    summarize_parameter_grid,
)
from vortex.rpvt.preservation import check_all_variants


def build_rpvt_artifact_bundle(target: str, metric: str, limit_per_spec: int | None = 8) -> dict[str, object]:
    points = parameter_grid_for(target, metric, limit_per_spec=limit_per_spec)
    representative = representative_parameter_points(points)
    checks = check_all_variants(_sample_seed(target, metric))
    return {
        "target": target,
        "metric": metric,
        "specs": [asdict(spec) for spec in specs_for(target, metric)],
        "parameter_grid": {
            "summary": summarize_parameter_grid(points),
            "points": [asdict(point) for point in points],
        },
        "representative_points": [asdict(point) for point in representative],
        "preservation": {
            "summary": {
                "checked": len(checks),
                "preserved": sum(1 for check in checks if check.preserved),
                "failed": [check.construction for check in checks if not check.preserved],
            },
            "checks": [asdict(check) for check in checks],
        },
    }


def write_rpvt_artifacts(
    output_dir: Path,
    *,
    target: str | None = None,
    metric: str | None = None,
    limit_per_spec: int | None = 8,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if target is not None and metric is not None:
        bundle = build_rpvt_artifact_bundle(target, metric, limit_per_spec=limit_per_spec)
    else:
        bundle = build_all_rpvt_artifacts(limit_per_spec=limit_per_spec)
    (output_dir / "rpvt_artifacts.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output_dir / "rpvt_parameter_grid.jsonl").open("w", encoding="utf-8") as handle:
        for point in _iter_points(bundle):
            handle.write(json.dumps(point, sort_keys=True) + "\n")
    return bundle


def build_all_rpvt_artifacts(limit_per_spec: int | None = 8) -> dict[str, object]:
    pairs = [
        ("qdrant", "l1"),
        ("qdrant", "l2"),
        ("qdrant", "cosine"),
        ("qdrant", "ip"),
        ("weaviate", "l1"),
        ("weaviate", "l2"),
        ("weaviate", "cosine"),
        ("weaviate", "ip"),
        ("weaviate", "hamming"),
        ("milvus", "l2"),
        ("milvus", "ip"),
        ("milvus", "cosine"),
        ("milvus", "hamming"),
        ("milvus", "jaccard"),
        ("faiss", "l1"),
        ("faiss", "l2"),
        ("faiss", "ip"),
        ("faiss", "cosine"),
        ("faiss", "hamming"),
        ("faiss", "jaccard"),
    ]
    bundles = [build_rpvt_artifact_bundle(target, metric, limit_per_spec=limit_per_spec) for target, metric in pairs]
    return {
        "target": "all",
        "metric": "all",
        "bundles": bundles,
        "summary": {
            "target_metric_pairs": len(bundles),
            "parameter_points": sum(int(bundle["parameter_grid"]["summary"]["total"]) for bundle in bundles),
            "preservation_checks": sum(int(bundle["preservation"]["summary"]["checked"]) for bundle in bundles),
        },
    }


def _iter_points(bundle: dict[str, object]):
    if "bundles" in bundle:
        for child in bundle["bundles"]:
            yield from _iter_points(child)
        return
    grid = bundle["parameter_grid"]
    if isinstance(grid, dict):
        points = grid.get("points", [])
        if isinstance(points, list):
            yield from points


def _sample_seed(target: str, metric: str) -> MaterializedSeed:
    query, candidates = _sample_vectors(metric)
    return MaterializedSeed(
        seed_id=f"{target}/{metric}/rpvt-artifact/q000000/cfg000",
        target=target,
        metric=metric,
        dataset="rpvt-artifact",
        query_index=0,
        top_k=min(3, len(candidates)),
        vector_dimension=len(query) if not isinstance(query[0], set) else 16,
        query_vector=query,
        candidate_ids=list(range(1, len(candidates) + 1)),
        candidate_vectors=candidates,
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )


def _sample_vectors(metric: str):
    if metric == "hamming":
        return [1, 0, 1, 0, 1, 0, 1, 0], [
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ]
    if metric == "jaccard":
        return {1, 3, 5, 7}, [{1, 3, 5, 7}, {1, 3, 5}, {1, 9}, {2, 4, 6}]
    return [1.0, 0.5, -0.25, 0.75], [
        [1.0, 0.5, -0.25, 0.75],
        [0.75, 0.5, -0.25, 0.5],
        [0.0, 1.0, 0.0, 0.0],
        [-0.5, 0.25, 0.5, 0.25],
    ]
