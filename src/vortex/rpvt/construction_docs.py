from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from vortex.rpvt.instances import rpvt_instance_specs
from vortex.rpvt.registry import rpvt_variants


@dataclass(frozen=True)
class RPVTConstructionDoc:
    metric: str
    construction: str
    family: str
    matrix_form: str
    parameterization: tuple[str, ...]
    validity_conditions: tuple[str, ...]
    preservation_argument: str
    stress_intent: tuple[str, ...]
    expected_score_relation: str


def construction_docs() -> tuple[RPVTConstructionDoc, ...]:
    seen = set()
    docs = []
    for spec in rpvt_instance_specs():
        key = (spec.metric, spec.construction)
        if key in seen:
            continue
        seen.add(key)
        docs.append(_doc_for(spec.metric, spec.construction, spec.family, spec.validity_conditions, spec.stress_tags))
    return tuple(sorted(docs, key=lambda doc: (doc.metric, doc.family, doc.construction)))


def construction_doc_for(metric: str, construction: str) -> RPVTConstructionDoc:
    normalized_metric = metric.lower()
    for doc in construction_docs():
        if doc.metric == normalized_metric and doc.construction == construction:
            return doc
    if construction not in rpvt_variants(normalized_metric):
        raise ValueError(f"unknown RPVT construction for {metric}: {construction}")
    raise ValueError(f"construction is registered but missing documentation: {metric}/{construction}")


def metric_construction_table() -> dict[str, dict[str, list[str]]]:
    table: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for doc in construction_docs():
        table[doc.metric][doc.family].append(doc.construction)
    return {
        metric: {family: sorted(constructions) for family, constructions in sorted(families.items())}
        for metric, families in sorted(table.items())
    }


def _doc_for(metric: str, construction: str, family: str, validity: tuple[str, ...], tags: tuple[str, ...]) -> RPVTConstructionDoc:
    return RPVTConstructionDoc(
        metric=metric,
        construction=construction,
        family=family,
        matrix_form=_matrix_form(metric, construction, family),
        parameterization=_parameterization(construction, family),
        validity_conditions=validity,
        preservation_argument=_preservation_argument(metric, construction, family),
        stress_intent=_stress_intent(metric, construction, family, tags),
        expected_score_relation=_score_relation(metric, family),
    )


def _matrix_form(metric: str, construction: str, family: str) -> str:
    if construction in {"affine_similarity", "affine_scale_translate"}:
        return "x' = s*x + b, q' = s*q + b, s > 0"
    if construction == "affine_positive_scale":
        return "x' = s*x, q' = s*q, s > 0"
    if construction == "affine_translation":
        return "x' = x + b, q' = q + b"
    if construction in {"affine_zero_padding", "cosine_zero_padding"}:
        return "x' = [x, 0...0], q' = [q, 0...0]"
    if construction == "affine_constant_padding":
        return "x' = [x, c...c], q' = [q, c...c]"
    if "permutation" in construction:
        return "x' = P*x, q' = P*q where P is a permutation matrix"
    if "sign_flip" in construction or construction == "l1_signed_permutation":
        return "x' = D*P*x, q' = D*P*q where D has +/-1 diagonal"
    if "householder" in construction:
        return "x' = (I - 2vv^T/(v^Tv))*x, q' = (I - 2vv^T/(v^Tv))*q"
    if "rotation" in construction:
        return "x' = R*x, q' = R*q where R is a block orthonormal rotation"
    if "embedding" in construction and metric == "ip":
        return "x' = [A*x, 0], q' = [A*q, 0] with A^T A = I"
    if "embedding" in construction:
        return "x' = [A*x, c], q' = [A*q, c] with A^T A = I"
    if construction.startswith("bitwise_xor"):
        return "x' = x XOR m, q' = q XOR m"
    if construction.startswith("set_"):
        return "x' = f(x), q' = f(q) where f is a universe bijection"
    if family.startswith("cosine") and "scale" in construction:
        return "x' = a_x*x, q' = a_q*q with all scales positive"
    if family.startswith("ip") and "scale" in construction:
        return "x' = a_x*x, q' = a_q*q with a_x*a_q > 0"
    return "x' = T(x), q' = T(q)"


def _parameterization(construction: str, family: str) -> tuple[str, ...]:
    params = []
    if "scale" in construction:
        params.extend(["positive scale", "scale distribution"])
    if "translate" in construction or "translation" in construction:
        params.extend(["translation magnitude", "translation direction"])
    if "padding" in construction or "embedding" in construction:
        params.extend(["appended dimensions", "appended constant", "dimension growth policy"])
    if "permutation" in construction or "block_swap" in construction:
        params.extend(["permutation seed", "block size"])
    if "sign_flip" in construction:
        params.extend(["sign mask seed", "mask density"])
    if "householder" in construction:
        params.extend(["reflection vector seed", "reflection vector normalization"])
    if "rotation" in construction:
        params.extend(["rotation angle", "rotation plane", "block count"])
    if construction.startswith("bitwise_xor"):
        params.extend(["xor mask seed", "mask density", "mask topology"])
    if construction.startswith("set_"):
        params.extend(["universe size", "bijection seed", "relabeling arithmetic"])
    if not params:
        params.append(f"default {family} parameters")
    return tuple(dict.fromkeys(params))


def _preservation_argument(metric: str, construction: str, family: str) -> str:
    if metric in {"l1", "l2"} and family == "affine":
        return "Shared translation cancels in pairwise differences and positive scaling applies a monotone key map."
    if metric == "l1":
        return "Signed permutations preserve coordinate-wise absolute differences, so L1 distances are unchanged."
    if metric == "l2":
        return "Orthonormal maps preserve Euclidean norms and zero/constant shared embeddings add the same invariant offset."
    if metric == "ip":
        return "Orthonormal maps preserve dot products, and positive query/data scales multiply every score by a positive constant."
    if metric == "cosine":
        return "Positive vector scaling and orthonormal maps preserve angles; zero embeddings keep norms and dot products aligned."
    if metric == "hamming":
        return "XOR with the same mask is a bijection and leaves the number of differing bit positions unchanged."
    if metric == "jaccard":
        return "A universe bijection preserves set intersection and union cardinalities, so Jaccard similarity is unchanged."
    return "The transformed ranking key is related to the original key by a monotone mapping."


def _stress_intent(metric: str, construction: str, family: str, tags: tuple[str, ...]) -> tuple[str, ...]:
    intent = [f"exercise {metric} ranking preservation", f"cover {family} construction"]
    if "dimension_change" in tags:
        intent.append("force schema/index recreation with changed vector dimensionality")
    if "matrix_kernel" in tags:
        intent.append("stress coordinate-order and SIMD/kernel assumptions")
    if "precision" in tags:
        intent.append("stress finite precision score thresholds and tie margins")
    if "quantized_rescore" in tags:
        intent.append("stress quantized candidate recall followed by rescoring")
    if construction.startswith("bitwise_xor"):
        intent.append("stress binary distance invariance through bit-mask bijections")
    if construction.startswith("set_"):
        intent.append("stress sparse/set payload relabeling without changing overlap ratios")
    return tuple(dict.fromkeys(intent))


def _score_relation(metric: str, family: str) -> str:
    if metric in {"l1", "l2"} and family == "affine":
        return "distance' = a * distance + b where a > 0 and b is constant across candidates"
    if metric in {"l1", "l2", "hamming", "jaccard", "cosine"}:
        return "ranking_key' = ranking_key"
    if metric == "ip":
        return "score' = a * score where a > 0"
    return "ranking_key' is monotone in ranking_key"
