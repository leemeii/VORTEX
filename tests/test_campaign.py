import json
from pathlib import Path

from vortex.campaign import run_campaign
from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult


class StableAdapter:
    def run_seed(self, seed):
        return QdrantSearchResult(seed.candidate_ids[: seed.top_k], [1.0, 0.5], {})


def test_campaign_writes_valid_invalid_and_summary():
    output_dir = Path("test_outputs/campaign/basic")
    valid_seed = _seed("valid", [[0.0], [1.0], [3.0]])
    invalid_seed = _seed("invalid", [[1.0], [-1.0], [3.0]])

    summary = run_campaign([valid_seed, invalid_seed], output_dir, StableAdapter())

    assert summary.attempted == 2
    assert summary.valid == 1
    assert summary.invalid == 1
    assert summary.passed == 1
    invalid = json.loads((output_dir / "invalid_seeds.jsonl").read_text(encoding="utf-8"))
    assert invalid["reason"] == "top_k_tie"
    summary_json = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["valid"] == 1


def _seed(name, vectors):
    return MaterializedSeed(
        seed_id=f"qdrant/l2/tiny/{name}",
        target="qdrant",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=1,
        query_vector=[0.0],
        candidate_ids=[1, 2, 3],
        candidate_vectors=vectors,
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )
