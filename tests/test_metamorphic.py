import json
from pathlib import Path

from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult
from vortex.metamorphic import run_metamorphic_cases


class StableAdapter:
    def run_seed(self, seed: MaterializedSeed):
        return QdrantSearchResult(ordered_ids=seed.candidate_ids[: seed.top_k], scores=[1.0, 0.5], raw={})


def test_metamorphic_runner_writes_passed_when_ids_match():
    seed = _seed()
    output_dir = Path("test_outputs/metamorphic/pass")

    summary = run_metamorphic_cases([seed], output_dir, StableAdapter())

    assert summary.passed == 1
    assert summary.mismatches == 0
    passed = json.loads((output_dir / "passed.jsonl").read_text(encoding="utf-8"))
    assert passed["seed_id"] == seed.seed_id
    assert passed["original_ordered_ids"] == [1, 2]
    assert passed["mutant_ordered_ids"] == [1, 2]
    assert passed["rpvt_params"]
    assert passed["rpvt_key_map"]
    assert passed["rpvt_validity_checks"]
    assert passed["seed_dimension"] == 2
    assert passed["mutant_dimension"] == 5


def test_metamorphic_runner_can_execute_multiple_rpvt_constructions():
    seed = _seed()
    output_dir = Path("test_outputs/metamorphic/multi")

    summary = run_metamorphic_cases(
        [seed],
        output_dir,
        StableAdapter(),
        constructions=("affine_similarity", "affine_scale_translate"),
    )

    assert summary.attempted == 2
    assert summary.passed == 2
    records = [
        json.loads(line)
        for line in (output_dir / "passed.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["rpvt"] for record in records] == ["affine_similarity", "affine_scale_translate"]


def _seed():
    return MaterializedSeed(
        seed_id="qdrant/l2/tiny/q000000/cfg000",
        target="qdrant",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=2,
        query_vector=[1.0, 2.0],
        candidate_ids=[1, 2],
        candidate_vectors=[[1.0, 1.0], [3.0, 3.0]],
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )
