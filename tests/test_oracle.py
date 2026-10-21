from vortex.oracle import decide_metamorphic_relation, normalize_result, score_order_is_monotone
from vortex.qdrant_adapter import QdrantSearchResult


def test_oracle_passes_equal_ordered_ids():
    original = QdrantSearchResult([1, 2], [0.1, 0.2], {})
    mutant = QdrantSearchResult([1, 2], [0.3, 0.4], {})

    decision = decide_metamorphic_relation("qdrant", "l2", original, mutant, 2)

    assert decision.passed is True
    assert decision.comparable is True


def test_oracle_rejects_wrong_result_count_as_not_comparable():
    original = QdrantSearchResult([1], [0.1], {})
    mutant = QdrantSearchResult([1, 2], [0.1, 0.2], {})

    decision = decide_metamorphic_relation("qdrant", "l2", original, mutant, 2)

    assert decision.passed is False
    assert decision.comparable is False
    assert "wrong_result_count" in decision.reason


def test_normalize_result_handles_faiss_squared_l2_scores():
    result = normalize_result("faiss", "l2", QdrantSearchResult([1, 2], [4.0, 9.0], {}), 2)

    assert result.ranking_scores == (-2.0, -3.0)
    assert score_order_is_monotone(result)
