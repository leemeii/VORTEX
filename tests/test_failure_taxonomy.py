from vortex.failure_taxonomy import classify_failure, summarize_failures


def test_classify_failure_uses_oracle_decision_and_validation_stage():
    payload = {
        "oracle_decision": {"status": "mismatch", "reason": "ranking changed after transformation"},
        "trace": [{"stage": "exact_or_flat", "status": "passed"}],
    }

    classification = classify_failure(payload)

    assert classification.category == "confirmed_logic_bug"
    assert "metamorphic ranking violation" in classification.signals


def test_summarize_failures_counts_categories_and_targets():
    summary = summarize_failures(
        [
            {"target": "qdrant", "metric": "l2", "exception": "timeout"},
            {"target": "milvus", "metric": "ip", "validation_category": "localized_approximation"},
        ]
    )

    assert summary.total == 2
    assert summary.by_category["execution_failure"] == 1
    assert summary.by_target_metric["milvus/ip"] == 1
