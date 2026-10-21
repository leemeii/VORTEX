from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.api_profiles import api_profiles_for
from vortex.rpvt.policy import select_policy_constructions
from vortex.targets import get_target, get_targets


@dataclass(frozen=True)
class CampaignCell:
    target: str
    metric: str
    api_profile_id: str
    rpvt_construction: str
    seed_slice: str
    expected_artifacts: tuple[str, ...]
    validation_route: tuple[str, ...]


@dataclass(frozen=True)
class CampaignMatrix:
    total_cells: int
    by_target_metric: dict[str, int]
    by_rpvt: dict[str, int]
    by_api_profile: dict[str, int]
    cells: tuple[CampaignCell, ...]


def build_campaign_matrix(
    *,
    targets: tuple[str, ...] | None = None,
    metrics: tuple[str, ...] | None = None,
    max_api_profiles: int = 16,
    max_rpvt: int = 8,
    seed_slice: str = "part-00000",
) -> CampaignMatrix:
    if max_api_profiles <= 0:
        raise ValueError("max_api_profiles must be positive")
    if max_rpvt <= 0:
        raise ValueError("max_rpvt must be positive")
    cells = []
    for target, metric in _target_metric_pairs(targets, metrics):
        api_profiles = [profile for profile in api_profiles_for(target, metric) if profile.executable][:max_api_profiles]
        constructions = select_policy_constructions(target, metric, limit=max_rpvt)
        for profile in api_profiles:
            for construction in constructions:
                cells.append(
                    CampaignCell(
                        target=target,
                        metric=metric,
                        api_profile_id=profile.profile_id,
                        rpvt_construction=construction,
                        seed_slice=seed_slice,
                        expected_artifacts=_expected_artifacts(target, metric, construction),
                        validation_route=_validation_route(profile.quantization_config.get("kind", "none")),
                    )
                )
    return _matrix_from_cells(cells)


def write_campaign_matrix(
    output_dir: Path,
    *,
    targets: tuple[str, ...] | None = None,
    metrics: tuple[str, ...] | None = None,
    max_api_profiles: int = 16,
    max_rpvt: int = 8,
    seed_slice: str = "part-00000",
) -> CampaignMatrix:
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = build_campaign_matrix(
        targets=targets,
        metrics=metrics,
        max_api_profiles=max_api_profiles,
        max_rpvt=max_rpvt,
        seed_slice=seed_slice,
    )
    (output_dir / "campaign_matrix.json").write_text(json.dumps(_matrix_payload(matrix), indent=2, sort_keys=True) + "\n")
    with (output_dir / "campaign_cells.jsonl").open("w", encoding="utf-8") as handle:
        for cell in matrix.cells:
            handle.write(json.dumps(asdict(cell), sort_keys=True) + "\n")
    return matrix


def _target_metric_pairs(targets: tuple[str, ...] | None, metrics: tuple[str, ...] | None) -> tuple[tuple[str, str], ...]:
    selected_targets = targets or tuple(target.name for target in get_targets())
    pairs = []
    for target in selected_targets:
        target_spec = get_target(target)
        selected_metrics = metrics or target_spec.metrics
        for metric in selected_metrics:
            if metric in target_spec.metrics:
                pairs.append((target, metric))
    return tuple(pairs)


def _expected_artifacts(target: str, metric: str, construction: str) -> tuple[str, ...]:
    base = [
        f"artifacts/campaign/{target}/{metric}/results.jsonl",
        f"artifacts/campaign/{target}/{metric}/mismatches.jsonl",
        f"artifacts/inconsistency_validation/{target}/{metric}/validation.jsonl",
    ]
    if "padding" in construction or "embedding" in construction:
        base.append(f"artifacts/rpvt/{target}/{metric}/dimension_change.jsonl")
    if metric in {"hamming", "jaccard"}:
        base.append(f"artifacts/rpvt/{target}/{metric}/binary_set_checks.jsonl")
    return tuple(base)


def _validation_route(quantization_kind: object) -> tuple[str, ...]:
    route = ["observed", "expanded_search"]
    if str(quantization_kind) != "none":
        route.extend(["rescored_quantization", "no_quantization"])
    route.append("exact_or_flat")
    return tuple(route)


def _matrix_from_cells(cells: list[CampaignCell]) -> CampaignMatrix:
    by_target_metric: Counter[str] = Counter()
    by_rpvt: Counter[str] = Counter()
    by_api_profile: Counter[str] = Counter()
    for cell in cells:
        by_target_metric[f"{cell.target}/{cell.metric}"] += 1
        by_rpvt[cell.rpvt_construction] += 1
        by_api_profile[cell.api_profile_id] += 1
    return CampaignMatrix(
        total_cells=len(cells),
        by_target_metric=dict(sorted(by_target_metric.items())),
        by_rpvt=dict(sorted(by_rpvt.items())),
        by_api_profile=dict(sorted(by_api_profile.items())),
        cells=tuple(cells),
    )


def _matrix_payload(matrix: CampaignMatrix) -> dict[str, object]:
    payload = asdict(matrix)
    payload["cells"] = [asdict(cell) for cell in matrix.cells]
    return payload
