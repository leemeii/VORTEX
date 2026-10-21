from __future__ import annotations
from dataclasses import dataclass
from vortex.rpvt.instances import RPVTInstanceSpec, specs_for
@dataclass(frozen=True)
class RPVTPolicy:
    target: str
    metric: str
    construction: str
    family: str
    enabled: bool
    priority: int
    rationale: tuple[str, ...]
    required_api_features: tuple[str, ...]
    escalation_modes: tuple[str, ...]
    artifact_fields: tuple[str, ...]
def policy_for(target: str, metric: str, construction: str) -> RPVTPolicy:
    for policy in ranked_policies(target, metric):
        if policy.construction == construction:
            return policy
    raise ValueError(f"unknown RPVT policy: {target}/{metric}/{construction}")
def ranked_policies(target: str, metric: str, include_disabled: bool = True) -> tuple[RPVTPolicy, ...]:
    policies = tuple(_policy_from_spec(spec) for spec in specs_for(target, metric))
    if not include_disabled:
        policies = tuple(policy for policy in policies if policy.enabled)
    return tuple(sorted(policies, key=lambda policy: (-policy.priority, policy.construction)))
def select_policy_constructions(target: str, metric: str, limit: int | None = None) -> tuple[str, ...]:
    policies = ranked_policies(target, metric, include_disabled=False)
    constructions = tuple(policy.construction for policy in policies)
    return constructions if limit is None else constructions[:limit]
def policy_manifest(target: str | None = None, metric: str | None = None) -> list[dict[str, object]]:
    targets = (target,) if target else ("qdrant", "weaviate", "milvus", "faiss")
    rows = []
    for current_target in targets:
        metrics = (metric,) if metric else _metrics_for_target(current_target)
        for current_metric in metrics:
            rows.extend(_policy_payload(policy) for policy in ranked_policies(current_target, current_metric))
    return rows
def _policy_from_spec(spec: RPVTInstanceSpec) -> RPVTPolicy:
    base = 50
    rationale = [
        "Preserves the metric ordering relation required by metamorphic oracle.",
        f"Exercises {spec.family} construction family for {spec.metric}.",
    ]
    required = ["insert", "search", "top_k"]
    escalation = ["observed", "expanded_search", "exact_search", "exact_or_flat"]
    fields = ["rpvt", "rpvt_params", "rpvt_key_map", "rpvt_validity_checks"]
    enabled = True
    base += _target_metric_priority(spec.target, spec.metric)
    base += _family_priority(spec.family)
    if "dimension_change" in spec.stress_tags:
        base += 12
        rationale.append("Dimension-changing variants stress schema recreation and vector-length handling.")
        required.append("collection_recreate")
    if "matrix_kernel" in spec.stress_tags:
        base += 10
        rationale.append("Matrix variants stress implementation paths that assume raw coordinate order.")
    if "quantized_rescore" in spec.stress_tags:
        base += 10
        rationale.append("Targets quantized recall/rescore behavior under a provably equivalent ranking.")
        required.append("quantization")
        escalation.extend(["rescored_quantization", "no_quantization"])
    if "precision" in spec.stress_tags:
        base += 8
        rationale.append("Targets finite-precision distance and score-threshold corner cases.")
    if "binary_index" in spec.stress_tags or spec.metric == "hamming":
        base += 8
        rationale.append("Targets binary index distance preservation through XOR bijections.")
    if spec.metric == "jaccard":
        base += 8
        rationale.append("Targets set relabeling while preserving intersection and union cardinalities.")
    if spec.target == "faiss" and spec.metric == "jaccard":
        required.append("python_reference_jaccard")
    if spec.target == "milvus" and spec.metric in {"hamming", "jaccard"} and spec.family not in {"hamming_xor", "jaccard_relabel"}:
        enabled = False
        rationale.append("Disabled because the construction family does not match the binary/set metric domain.")
    return RPVTPolicy(
        target=spec.target,
        metric=spec.metric,
        construction=spec.construction,
        family=spec.family,
        enabled=enabled,
        priority=max(0, min(100, base)),
        rationale=tuple(dict.fromkeys(rationale)),
        required_api_features=tuple(dict.fromkeys(required)),
        escalation_modes=tuple(dict.fromkeys(escalation)),
        artifact_fields=tuple(fields),
    )
def _target_metric_priority(target: str, metric: str) -> int:
    if target == "qdrant" and metric in {"l1", "l2"}:
        return 8
    if target == "weaviate" and metric == "cosine":
        return 10
    if target == "milvus" and metric == "ip":
        return 10
    if target == "faiss" and metric in {"hamming", "jaccard"}:
        return 12
    return 0


def _family_priority(family: str) -> int:
    priorities = {
        "affine": 8,
        "embedding": 14,
        "ip_embedding": 14,
        "cosine_embedding": 14,
        "orthonormal": 12,
        "ip_scaling": 12,
        "cosine_scaling": 12,
        "hamming_xor": 12,
        "jaccard_relabel": 12,
    }
    return priorities.get(family, 0)


def _metrics_for_target(target: str) -> tuple[str, ...]:
    if target == "qdrant":
        return ("l1", "l2", "cosine", "ip")
    if target == "weaviate":
        return ("l1", "l2", "cosine", "ip", "hamming")
    if target == "milvus":
        return ("l2", "ip", "cosine", "hamming", "jaccard")
    if target == "faiss":
        return ("l1", "l2", "ip", "cosine", "hamming", "jaccard")
    raise ValueError(f"unknown target: {target}")


def _policy_payload(policy: RPVTPolicy) -> dict[str, object]:
    return {
        "target": policy.target,
        "metric": policy.metric,
        "construction": policy.construction,
        "family": policy.family,
        "enabled": policy.enabled,
        "priority": policy.priority,
        "rationale": list(policy.rationale),
        "required_api_features": list(policy.required_api_features),
        "escalation_modes": list(policy.escalation_modes),
        "artifact_fields": list(policy.artifact_fields),
    }
