import json
from pathlib import Path

from vortex.contract import build_contract_review, update_contract_review, write_contract_reviews


def test_contract_review_uses_target_specific_checklist():
    review = build_contract_review({"seed_id": "s", "target": "milvus", "metric": "ip", "rpvt": "orthonormal_ip"})

    assert review.target == "milvus"
    assert "index_contract" in {check.name for check in review.checks}
    assert review.verdict == "pending"


def test_update_contract_review_derives_verdict():
    review = build_contract_review({"seed_id": "s", "target": "faiss", "metric": "l2", "rpvt": "l2_householder"})
    for check in review.checks:
        review = update_contract_review(review, check.name, "not_documented", "not covered")

    assert review.verdict == "reportable_candidate"


def test_write_contract_reviews_outputs_jsonl_and_summary():
    root = Path("test_outputs/contract/basic")
    root.mkdir(parents=True, exist_ok=True)
    review_file = root / "manual_contract_review.jsonl"
    review_file.write_text(
        json.dumps({"seed_id": "s", "target": "qdrant", "metric": "l2", "rpvt": "affine_similarity"}) + "\n",
        encoding="utf-8",
    )

    reviews = write_contract_reviews(review_file, root / "out")

    assert len(reviews) == 1
    assert (root / "out" / "contract_reviews.jsonl").exists()
    assert json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))["pending"] == 1
