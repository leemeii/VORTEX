from pathlib import Path

from vortex.execution_plan import build_execution_plan, write_execution_plan


def test_build_execution_plan_creates_shards_with_api_and_rpvt_counts():
    plan = build_execution_plan(targets=("qdrant",), metrics=("l2",), seed_limit_per_metric=12, shard_size=5)

    assert plan.total_seeds == 12
    assert plan.total_shards == 3
    assert plan.shards[0].target == "qdrant"
    assert plan.shards[0].rpvt_constructions
    assert plan.api_profiles >= 1


def test_write_execution_plan_outputs_manifest_and_shards():
    output = Path("test_outputs/execution_plan/basic")

    plan = write_execution_plan(output, targets=("faiss",), metrics=("hamming",), seed_limit_per_metric=7, shard_size=3)

    assert plan.total_shards == 3
    assert (output / "execution_plan.json").exists()
    assert (output / "shards.jsonl").exists()
