from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.api_profiles import api_profiles_for
from vortex.rpvt.policy import select_policy_constructions
from vortex.targets import get_target, get_targets


@dataclass(frozen=True)
class ExecutionShard:
    shard_id: str
    target: str
    metric: str
    seed_offset: int
    seed_limit: int
    rpvt_constructions: tuple[str, ...]
    api_profile_ids: tuple[str, ...]
    validation_stages: tuple[str, ...]
    artifact_dir: str


@dataclass(frozen=True)
class ExecutionPlan:
    total_seeds: int
    total_shards: int
    api_profiles: int
    rpvt_constructions: int
    validation_stages: tuple[str, ...]
    shards: tuple[ExecutionShard, ...]


def build_execution_plan(
    *,
    targets: tuple[str, ...] | None = None,
    metrics: tuple[str, ...] | None = None,
    seed_limit_per_metric: int = 1000,
    shard_size: int = 100,
    rpvt_limit: int = 8,
) -> ExecutionPlan:
    if seed_limit_per_metric <= 0:
        raise ValueError("seed_limit_per_metric must be positive")
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    selected_targets = targets or tuple(target.name for target in get_targets())
    shards: list[ExecutionShard] = []
    total_api_profiles = 0
    total_rpvt = 0
    validation = ("observed", "expanded_search", "rescored_quantization", "no_quantization", "exact_or_flat")
    for target in selected_targets:
        target_spec = get_target(target)
        selected_metrics = tuple(metric for metric in (metrics or target_spec.metrics) if metric in target_spec.metrics)
        for metric in selected_metrics:
            profiles = tuple(profile for profile in api_profiles_for(target, metric) if profile.executable)
            constructions = select_policy_constructions(target, metric, limit=rpvt_limit)
            total_api_profiles += len(profiles)
            total_rpvt += len(constructions)
            for shard_index, offset in enumerate(range(0, seed_limit_per_metric, shard_size)):
                limit = min(shard_size, seed_limit_per_metric - offset)
                shards.append(
                    ExecutionShard(
                        shard_id=f"{target}-{metric}-{shard_index:05d}",
                        target=target,
                        metric=metric,
                        seed_offset=offset,
                        seed_limit=limit,
                        rpvt_constructions=constructions,
                        api_profile_ids=tuple(profile.profile_id for profile in profiles[:16]),
                        validation_stages=validation,
                        artifact_dir=f"artifacts/campaign/{target}/{metric}/shard-{shard_index:05d}",
                    )
                )
    return ExecutionPlan(
        total_seeds=sum(shard.seed_limit for shard in shards),
        total_shards=len(shards),
        api_profiles=total_api_profiles,
        rpvt_constructions=total_rpvt,
        validation_stages=validation,
        shards=tuple(shards),
    )


def write_execution_plan(
    output_dir: Path,
    *,
    targets: tuple[str, ...] | None = None,
    metrics: tuple[str, ...] | None = None,
    seed_limit_per_metric: int = 1000,
    shard_size: int = 100,
    rpvt_limit: int = 8,
) -> ExecutionPlan:
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_execution_plan(
        targets=targets,
        metrics=metrics,
        seed_limit_per_metric=seed_limit_per_metric,
        shard_size=shard_size,
        rpvt_limit=rpvt_limit,
    )
    (output_dir / "execution_plan.json").write_text(json.dumps(_plan_payload(plan), indent=2, sort_keys=True) + "\n")
    with (output_dir / "shards.jsonl").open("w", encoding="utf-8") as handle:
        for shard in plan.shards:
            handle.write(json.dumps(asdict(shard), sort_keys=True) + "\n")
    return plan


def _plan_payload(plan: ExecutionPlan) -> dict[str, object]:
    payload = asdict(plan)
    payload["shards"] = [asdict(shard) for shard in plan.shards]
    return payload
