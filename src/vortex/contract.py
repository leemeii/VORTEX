from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ContractCheck:
    name: str
    question: str
    expected_evidence: str
    status: str = "pending"
    note: str = ""


@dataclass(frozen=True)
class ContractReview:
    seed_id: str
    target: str
    metric: str
    rpvt: str
    checks: tuple[ContractCheck, ...]
    verdict: str = "pending"


_TARGET_DOC_TOPICS = {
    "qdrant": (
        ("metric_semantics", "Does Qdrant document this distance/similarity ordering?", "metric documentation"),
        ("exact_search", "Does exact=true promise exhaustive search for this vector type?", "search parameters documentation"),
        ("quantization", "Is quantized rescoring/oversampling behavior documented for this case?", "quantization documentation"),
        ("score_threshold", "Is score_threshold inclusive/exclusive behavior documented?", "search documentation"),
        ("payload_filter", "Is payload filtering semantics documented for category equality?", "filter documentation"),
        ("numeric_precision", "Is float32 precision documented for this path?", "collection/vector documentation"),
    ),
    "weaviate": (
        ("metric_semantics", "Does Weaviate document this distance convention?", "distance metrics documentation"),
        ("vector_index", "Does the vectorIndexType/config promise exact or approximate behavior?", "vector index documentation"),
        ("quantization", "Is SQ/PQ/BQ/RQ behavior documented, including rescoring?", "vector index compression documentation"),
        ("where_filter", "Is where filter behavior documented for this query form?", "filter documentation"),
        ("result_order", "Is result ordering documented when distances are equal or rounded?", "GraphQL search documentation"),
    ),
    "milvus": (
        ("metric_semantics", "Does Milvus document metric type and returned distance/similarity convention?", "metric documentation"),
        ("index_contract", "Does the selected index promise exact or approximate behavior?", "index documentation"),
        ("search_params", "Are nprobe/ef/radius/range_filter semantics documented?", "search parameter documentation"),
        ("quantization", "Are IVF_SQ8/IVF_PQ compression effects documented?", "index documentation"),
        ("scalar_filter", "Is scalar expr filtering documented for collection search?", "filter documentation"),
    ),
    "faiss": (
        ("metric_semantics", "Does Faiss document metric and score direction for this index?", "Faiss metrics wiki"),
        ("index_contract", "Is this index documented as exact or approximate?", "Faiss indexes wiki"),
        ("training", "Does the index require training and was training performed?", "Faiss index documentation"),
        ("binary_index", "Are binary index Hamming semantics documented for this path?", "Faiss binary indexes wiki"),
        ("quantization", "Are SQ/PQ approximation effects documented for this index?", "Faiss indexes wiki"),
    ),
}


def build_contract_review(payload: dict[str, object]) -> ContractReview:
    target = str(payload.get("target", "unknown"))
    topics = _TARGET_DOC_TOPICS.get(target, ())
    checks = tuple(ContractCheck(name=name, question=question, expected_evidence=evidence) for name, question, evidence in topics)
    return ContractReview(
        seed_id=str(payload.get("seed_id", "unknown")),
        target=target,
        metric=str(payload.get("metric", "unknown")),
        rpvt=str(payload.get("rpvt", "unknown")),
        checks=checks,
    )


def write_contract_reviews(manual_review_file: Path, output_dir: Path) -> list[ContractReview]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reviews = []
    with manual_review_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                reviews.append(build_contract_review(json.loads(line)))
    with (output_dir / "contract_reviews.jsonl").open("w", encoding="utf-8") as handle:
        for review in reviews:
            handle.write(json.dumps(_review_payload(review), sort_keys=True) + "\n")
    summary = {
        "reviews": len(reviews),
        "pending": sum(1 for review in reviews if review.verdict == "pending"),
        "targets": sorted({review.target for review in reviews}),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return reviews


def update_contract_review(review: ContractReview, check_name: str, status: str, note: str) -> ContractReview:
    if status not in {"pending", "documented", "not_documented", "not_applicable"}:
        raise ValueError(f"invalid contract check status: {status}")
    checks = []
    found = False
    for check in review.checks:
        if check.name == check_name:
            checks.append(ContractCheck(check.name, check.question, check.expected_evidence, status=status, note=note))
            found = True
        else:
            checks.append(check)
    if not found:
        raise ValueError(f"unknown contract check: {check_name}")
    return ContractReview(
        seed_id=review.seed_id,
        target=review.target,
        metric=review.metric,
        rpvt=review.rpvt,
        checks=tuple(checks),
        verdict=_verdict(tuple(checks)),
    )


def _verdict(checks: tuple[ContractCheck, ...]) -> str:
    if any(check.status == "pending" for check in checks):
        return "pending"
    if any(check.status == "documented" for check in checks):
        return "explained_by_contract"
    return "reportable_candidate"


def _review_payload(review: ContractReview) -> dict[str, object]:
    payload = asdict(review)
    payload["checks"] = [asdict(check) for check in review.checks]
    return payload
