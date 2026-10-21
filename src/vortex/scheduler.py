from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

from vortex.targets import get_targets


@dataclass(frozen=True)
class CampaignShard:
    shard_id: str
    target: str
    metric: str
    seed_file: str
    output_dir: str
    offset: int
    limit: int
    candidate_count: int
    rpvt_constructions: str
    status: str = "pending"
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    summary: dict[str, object] | None = None


@dataclass(frozen=True)
class CampaignRun:
    run_id: str
    created_at: float
    root_dir: str
    shards: tuple[CampaignShard, ...]


def build_campaign_run(
    root_dir: Path,
    seeds_root: Path = Path("corpus/seeds"),
    shard_size: int = 1000,
    candidate_count: int = 1000,
    rpvt_constructions: str = "default",
) -> CampaignRun:
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    created_at = time.time()
    run_id = f"run-{int(created_at)}"
    shards = []
    for target in get_targets():
        for metric in target.metrics:
            seed_file = seeds_root / target.name / metric / "part-00000.jsonl"
            total = _line_count(seed_file) if seed_file.exists() else 0
            for offset in range(0, total, shard_size):
                limit = min(shard_size, total - offset)
                shard_id = f"{target.name}-{metric}-{offset:08d}-{limit:06d}"
                shards.append(
                    CampaignShard(
                        shard_id=shard_id,
                        target=target.name,
                        metric=metric,
                        seed_file=str(seed_file),
                        output_dir=str(root_dir / target.name / metric / shard_id),
                        offset=offset,
                        limit=limit,
                        candidate_count=candidate_count,
                        rpvt_constructions=rpvt_constructions,
                    )
                )
    return CampaignRun(run_id=run_id, created_at=created_at, root_dir=str(root_dir), shards=tuple(shards))


def write_campaign_run(run: CampaignRun, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_run_payload(run), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_campaign_run(path: Path) -> CampaignRun:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return CampaignRun(
        run_id=str(payload["run_id"]),
        created_at=float(payload["created_at"]),
        root_dir=str(payload["root_dir"]),
        shards=tuple(CampaignShard(**item) for item in payload["shards"]),
    )


def next_pending_shard(run: CampaignRun) -> CampaignShard | None:
    for shard in run.shards:
        if shard.status in {"pending", "failed"}:
            return shard
    return None


def mark_shard_started(run: CampaignRun, shard_id: str) -> CampaignRun:
    return _replace_shard(
        run,
        shard_id,
        lambda shard: replace(shard, status="running", attempts=shard.attempts + 1, started_at=time.time()),
    )


def mark_shard_finished(run: CampaignRun, shard_id: str, summary: dict[str, object]) -> CampaignRun:
    return _replace_shard(
        run,
        shard_id,
        lambda shard: replace(shard, status="completed", finished_at=time.time(), summary=summary),
    )


def mark_shard_failed(run: CampaignRun, shard_id: str, error: str) -> CampaignRun:
    return _replace_shard(
        run,
        shard_id,
        lambda shard: replace(shard, status="failed", finished_at=time.time(), summary={"error": error}),
    )


def campaign_progress(run: CampaignRun) -> dict[str, object]:
    total = len(run.shards)
    by_status: dict[str, int] = {}
    by_target_metric: dict[str, dict[str, int]] = {}
    for shard in run.shards:
        by_status[shard.status] = by_status.get(shard.status, 0) + 1
        key = f"{shard.target}/{shard.metric}"
        bucket = by_target_metric.setdefault(key, {})
        bucket[shard.status] = bucket.get(shard.status, 0) + 1
    return {
        "run_id": run.run_id,
        "total_shards": total,
        "by_status": by_status,
        "by_target_metric": by_target_metric,
        "completed_fraction": by_status.get("completed", 0) / total if total else 0.0,
    }


def materialized_shard_lines(seed_file: Path, offset: int, limit: int) -> Iterable[str]:
    with seed_file.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < offset:
                continue
            if index >= offset + limit:
                break
            yield line


def _replace_shard(run: CampaignRun, shard_id: str, update) -> CampaignRun:
    shards = []
    found = False
    for shard in run.shards:
        if shard.shard_id == shard_id:
            shards.append(update(shard))
            found = True
        else:
            shards.append(shard)
    if not found:
        raise ValueError(f"unknown shard: {shard_id}")
    return replace(run, shards=tuple(shards))


def _run_payload(run: CampaignRun) -> dict[str, object]:
    return {
        "run_id": run.run_id,
        "created_at": run.created_at,
        "root_dir": run.root_dir,
        "shards": [asdict(shard) for shard in run.shards],
        "progress": campaign_progress(run),
    }


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)
