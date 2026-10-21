import json
from pathlib import Path

from vortex.inconsistency import accuracy_escalation_plan, validate_inconsistencies
from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult


class ResolvesAtLevelAdapter:
    def __init__(self, passing_level):
        self.passing_level = passing_level

    def run_seed(self, seed):
        level = seed.query_config.get("accuracy_level")
        is_mutant = "/mutant/" in seed.seed_id
        if level == self.passing_level:
            return QdrantSearchResult([1, 2], [1.0, 0.5], {})
        return QdrantSearchResult([2, 1] if is_mutant else [1, 2], [1.0, 0.5], {})


class NeverResolvesAdapter:
    def run_seed(self, seed):
        is_mutant = "/mutant/" in seed.seed_id
        return QdrantSearchResult([2, 1] if is_mutant else [1, 2], [1.0, 0.5], {})


def test_accuracy_escalation_plan_uses_expected_order():
    plan = accuracy_escalation_plan(_seed())

    assert [seed.query_config["accuracy_level"] for seed in plan] == [
        "observed",
        "expanded_search",
        "rescored_quantization",
        "no_quantization",
        "exact_or_flat",
    ]
    assert plan[1].query_config["search_params"]["hnsw_ef"] == 1024
    assert plan[2].quantization_config["params"]["rescore"] is True
    assert plan[3].quantization_config == {"kind": "none", "params": {}}
    assert plan[4].index_config == {"kind": "flat", "params": {}}
    assert plan[4].query_config["search_params"] == {"exact": True}


def test_inconsistency_validation_localizes_approximation_effect():
    output = Path("test_outputs/inconsistency/localized")

    summary = validate_inconsistencies([_seed()], output, ResolvesAtLevelAdapter("expanded_search"))

    assert summary.localized_approximation == 1
    payload = json.loads((output / "localized_approximation.jsonl").read_text(encoding="utf-8"))
    assert payload["classification"] == "localized_approximation_effect"


def test_inconsistency_validation_records_exact_resolution_separately():
    output = Path("test_outputs/inconsistency/exact")

    summary = validate_inconsistencies([_seed()], output, ResolvesAtLevelAdapter("exact_or_flat"))

    assert summary.resolved_by_exact == 1
    payload = json.loads((output / "resolved_by_exact.jsonl").read_text(encoding="utf-8"))
    assert payload["classification"] == "resolved_by_exact_or_flat"


def test_inconsistency_validation_keeps_unresolved_cases_for_manual_contract_review():
    output = Path("test_outputs/inconsistency/manual")

    summary = validate_inconsistencies([_seed()], output, NeverResolvesAdapter())

    assert summary.manual_contract_review == 1
    payload = json.loads((output / "manual_contract_review.jsonl").read_text(encoding="utf-8"))
    assert payload["classification"] == "needs_manual_documented_contract_review"
    assert len(payload["trace"]) == 5


def _seed():
    return MaterializedSeed(
        seed_id="qdrant/l2/tiny/q000000/cfg000",
        target="qdrant",
        metric="l2",
        dataset="tiny",
        query_index=0,
        top_k=2,
        vector_dimension=1,
        query_vector=[0.0],
        candidate_ids=[1, 2, 3],
        candidate_vectors=[[0.0], [1.0], [2.0]],
        index_config={"kind": "hnsw", "params": {"m": 16, "ef_construct": 64}},
        query_config={"filter": None, "threshold": None, "search_params": {"hnsw_ef": 16}, "returned_fields": ["id"]},
        quantization_config={"kind": "scalar", "params": {"rescore": False, "oversampling": 1.0}},
    )
