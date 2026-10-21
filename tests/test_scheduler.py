from pathlib import Path

from vortex.scheduler import (
    build_campaign_run,
    campaign_progress,
    mark_shard_finished,
    mark_shard_started,
    next_pending_shard,
    read_campaign_run,
    write_campaign_run,
)


def test_campaign_run_manifest_tracks_shards_and_progress():
    seeds_root = Path("test_outputs/scheduler/seeds")
    seed_file = seeds_root / "qdrant" / "l2" / "part-00000.jsonl"
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_text("{}\n{}\n{}\n", encoding="utf-8")

    run = build_campaign_run(Path("test_outputs/scheduler/artifacts"), seeds_root=seeds_root, shard_size=2)

    assert len(run.shards) == 2
    shard = next_pending_shard(run)
    assert shard is not None
    run = mark_shard_started(run, shard.shard_id)
    run = mark_shard_finished(run, shard.shard_id, {"passed": 2})
    assert campaign_progress(run)["by_status"]["completed"] == 1


def test_campaign_run_manifest_round_trips():
    seeds_root = Path("test_outputs/scheduler/roundtrip-seeds")
    seed_file = seeds_root / "qdrant" / "l2" / "part-00000.jsonl"
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_text("{}\n", encoding="utf-8")
    path = Path("test_outputs/scheduler/run.json")

    run = build_campaign_run(Path("test_outputs/scheduler/artifacts"), seeds_root=seeds_root, shard_size=1)
    write_campaign_run(run, path)
    loaded = read_campaign_run(path)

    assert loaded.run_id == run.run_id
    assert loaded.shards[0].target == "qdrant"
