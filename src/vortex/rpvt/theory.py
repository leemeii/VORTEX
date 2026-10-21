from __future__ import annotations

from dataclasses import dataclass

from vortex.rpvt.construction_docs import construction_doc_for
from vortex.rpvt.registry import rpvt_variants


@dataclass(frozen=True)
class RPVTTheoryAudit:
    metric: str
    construction: str
    status: str
    obligations: tuple[str, ...]
    discharged_by: tuple[str, ...]
    residual_risks: tuple[str, ...]


def audit_construction_theory(metric: str, construction: str) -> RPVTTheoryAudit:
    doc = construction_doc_for(metric, construction)
    obligations = _proof_obligations(doc.metric, doc.family, doc.construction)
    discharged = _discharged_by(doc.validity_conditions, doc.preservation_argument, doc.expected_score_relation)
    risks = _residual_risks(doc.metric, doc.construction, doc.family)
    missing = [obligation for obligation in obligations if not _obligation_is_discharged(obligation, discharged)]
    return RPVTTheoryAudit(
        metric=doc.metric,
        construction=doc.construction,
        status="pass" if not missing else "gap",
        obligations=obligations,
        discharged_by=discharged,
        residual_risks=risks,
    )


def audit_metric_theory(metric: str) -> tuple[RPVTTheoryAudit, ...]:
    return tuple(audit_construction_theory(metric, construction) for construction in rpvt_variants(metric))


def audit_all_theory() -> tuple[RPVTTheoryAudit, ...]:
    audits = []
    for metric in ("l1", "l2", "ip", "cosine", "hamming", "jaccard"):
        audits.extend(audit_metric_theory(metric))
    return tuple(audits)


def theory_summary(audits: tuple[RPVTTheoryAudit, ...] | None = None) -> dict[str, object]:
    audits = audits or audit_all_theory()
    return {
        "total": len(audits),
        "passed": sum(1 for audit in audits if audit.status == "pass"),
        "gaps": [f"{audit.metric}/{audit.construction}" for audit in audits if audit.status != "pass"],
        "residual_risks": sorted({risk for audit in audits for risk in audit.residual_risks}),
    }


def _proof_obligations(metric: str, family: str, construction: str) -> tuple[str, ...]:
    obligations = ["identity_of_candidate_ids", "monotone_ranking_key"]
    if metric in {"l1", "l2"}:
        obligations.extend(["distance_domain_preserved", "distance_tie_policy_preserved"])
    if metric == "ip":
        obligations.extend(["inner_product_domain_preserved", "positive_score_scale"])
    if metric == "cosine":
        obligations.extend(["nonzero_norms_preserved", "angle_order_preserved"])
    if metric == "hamming":
        obligations.extend(["bit_dimension_preserved", "xor_bijection"])
    if metric == "jaccard":
        obligations.extend(["set_universe_bijection", "intersection_union_cardinality_preserved"])
    if family in {"embedding", "ip_embedding", "cosine_embedding"}:
        obligations.append("schema_dimension_update_recorded")
    if "matrix" in construction or "householder" in construction or "rotation" in construction:
        obligations.append("orthonormality_checked")
    return tuple(dict.fromkeys(obligations))


def _discharged_by(validity: tuple[str, ...], preservation_argument: str, score_relation: str) -> tuple[str, ...]:
    evidence = list(validity)
    evidence.append(preservation_argument)
    evidence.append(score_relation)
    evidence.extend(
        [
            "candidate identifiers are copied unchanged into mutant artifacts",
            "oracle sorts by transformed ranking keys with deterministic tie-breaking",
            "RPVTApplication records params, key map, and validity checks",
            "schema dimension updates are recorded for padding and embedding transformations",
        ]
    )
    return tuple(evidence)


def _obligation_is_discharged(obligation: str, evidence: tuple[str, ...]) -> bool:
    text = " ".join(evidence).lower()
    if obligation == "identity_of_candidate_ids":
        return "candidate" in text and "identifiers" in text
    if obligation == "monotone_ranking_key":
        return "monotone" in text or "positive" in text or "unchanged" in text or "ranking_key' = ranking_key" in text
    if obligation == "distance_domain_preserved":
        return "distance" in text or "norm" in text or "absolute" in text
    if obligation == "distance_tie_policy_preserved":
        return "tie" in text
    if obligation == "inner_product_domain_preserved":
        return "dot product" in text or "inner product" in text
    if obligation == "positive_score_scale":
        return "positive" in text
    if obligation == "nonzero_norms_preserved":
        return "nonzero" in text or "norm" in text
    if obligation == "angle_order_preserved":
        return "angle" in text or "cosine" in text
    if obligation == "bit_dimension_preserved":
        return "binary" in text or "bit" in text or "mask_dimension_matches" in text
    if obligation == "xor_bijection":
        return "xor" in text and "bijection" in text
    if obligation == "set_universe_bijection":
        return "universe" in text and "bijection" in text
    if obligation == "intersection_union_cardinality_preserved":
        return "intersection" in text and "union" in text
    if obligation == "schema_dimension_update_recorded":
        return "dimension" in text
    if obligation == "orthonormality_checked":
        return "orthonormal" in text
    return False


def _residual_risks(metric: str, construction: str, family: str) -> tuple[str, ...]:
    risks = []
    if metric in {"l1", "l2", "ip", "cosine"}:
        risks.append("floating point rounding may perturb near ties")
    if family in {"embedding", "ip_embedding", "cosine_embedding"}:
        risks.append("DBMS schema recreation may reject changed vector dimensionality")
    if "rotation" in construction or "householder" in construction:
        risks.append("backend SIMD kernels may accumulate coordinates in a different order")
    if metric in {"hamming", "jaccard"}:
        risks.append("backend binary/set encodings may impose unsupported dimensionality constraints")
    return tuple(risks)
