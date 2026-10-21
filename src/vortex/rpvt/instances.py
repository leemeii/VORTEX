from __future__ import annotations

from dataclasses import dataclass

from vortex.rpvt.registry import rpvt_variants
from vortex.targets import get_targets


@dataclass(frozen=True)
class RPVTInstanceSpec:
    target: str
    metric: str
    construction: str
    family: str
    parameter_domains: dict[str, tuple[object, ...]]
    validity_conditions: tuple[str, ...]
    key_map_template: str
    stress_tags: tuple[str, ...]


_FAMILY_BY_CONSTRUCTION = {
    "affine_similarity": "affine",
    "affine_scale_translate": "affine",
    "affine_positive_scale": "affine",
    "affine_translation": "affine",
    "affine_permutation": "orthonormal",
    "affine_sign_flip": "orthonormal",
    "affine_block_swap": "orthonormal",
    "affine_zero_padding": "embedding",
    "affine_constant_padding": "embedding",
    "l1_signed_permutation": "orthonormal",
    "l2_householder": "orthonormal",
    "l2_rotation_2d": "orthonormal",
    "l2_block_rotation": "orthonormal",
    "l2_orthonormal_embedding": "embedding",
    "orthonormal_ip": "ip_embedding",
    "orthonormal_ip_query_scale": "ip_scaling",
    "orthonormal_ip_data_scale": "ip_scaling",
    "orthonormal_ip_both_scale": "ip_scaling",
    "orthonormal_ip_permutation": "orthonormal",
    "orthonormal_ip_sign_flip": "orthonormal",
    "ip_householder": "orthonormal",
    "ip_rotation_2d": "orthonormal",
    "ip_scaled_orthonormal_embedding": "ip_embedding",
    "orthonormal_cosine": "cosine_embedding",
    "cosine_global_rescale": "cosine_scaling",
    "cosine_query_scale": "cosine_scaling",
    "cosine_per_data_scale": "cosine_scaling",
    "cosine_permutation": "orthonormal",
    "cosine_zero_padding": "embedding",
    "cosine_sign_flip": "orthonormal",
    "cosine_householder": "orthonormal",
    "cosine_rotation_2d": "orthonormal",
    "cosine_orthonormal_embedding": "embedding",
    "cosine_scaled_embedding": "cosine_embedding",
    "bitwise_xor": "hamming_xor",
    "bitwise_xor_block": "hamming_xor",
    "bitwise_xor_seeded": "hamming_xor",
    "bitwise_xor_alternating": "hamming_xor",
    "bitwise_xor_sparse": "hamming_xor",
    "set_relabeling": "jaccard_relabel",
    "set_reverse_relabeling": "jaccard_relabel",
    "set_cyclic_relabeling": "jaccard_relabel",
    "set_affine_mod_relabeling": "jaccard_relabel",
    "set_permutation_relabeling": "jaccard_relabel",
}


def rpvt_instance_specs() -> tuple[RPVTInstanceSpec, ...]:
    specs = []
    for target in get_targets():
        for metric in target.metrics:
            for construction in rpvt_variants(metric, target=target.name):
                specs.append(_instance_spec(target.name, metric, construction))
    return tuple(specs)


def specs_for(target: str, metric: str) -> tuple[RPVTInstanceSpec, ...]:
    normalized_target = target.lower()
    normalized_metric = metric.lower()
    return tuple(
        spec
        for spec in rpvt_instance_specs()
        if spec.target == normalized_target and spec.metric == normalized_metric
    )


def spec_for(target: str, metric: str, construction: str) -> RPVTInstanceSpec:
    for spec in specs_for(target, metric):
        if spec.construction == construction:
            return spec
    raise ValueError(f"unknown RPVT instance spec: {target}/{metric}/{construction}")


def _instance_spec(target: str, metric: str, construction: str) -> RPVTInstanceSpec:
    family = _FAMILY_BY_CONSTRUCTION[construction]
    return RPVTInstanceSpec(
        target=target,
        metric=metric,
        construction=construction,
        family=family,
        parameter_domains=_parameter_domains(construction),
        validity_conditions=_validity_conditions(metric, construction, family),
        key_map_template=_key_map_template(metric, family),
        stress_tags=_stress_tags(target, metric, construction, family),
    )


def _parameter_domains(construction: str) -> dict[str, tuple[object, ...]]:
    if "scale_translate" in construction:
        return {"scale": (0.5, 1.5, 2.0, 4.0), "translation_magnitude": (0.25, 0.5, 1.0)}
    if "positive_scale" in construction or "query_scale" in construction or "data_scale" in construction:
        return {"scale": (0.25, 0.5, 1.25, 2.0, 4.0)}
    if "padding" in construction or "embedding" in construction:
        return {"appended_dimensions": (1, 2, 3, 4, 8), "appended_value": (-1.0, 0.0, 0.5, 1.0)}
    if "permutation" in construction or "block_swap" in construction:
        return {"permutation_strategy": ("seeded", "block", "reverse")}
    if "sign_flip" in construction:
        return {"sign_strategy": ("alternating", "seeded")}
    if "householder" in construction:
        return {"direction_strategy": ("seeded_sign_vector", "basis_difference")}
    if "rotation" in construction:
        return {"angle": ("pi/6", "pi/4", "pi/3")}
    if construction.startswith("bitwise_xor"):
        return {"mask_strategy": ("alternating", "block", "seeded", "sparse")}
    if construction.startswith("set_"):
        return {"relabel_strategy": ("cyclic", "reverse", "affine_mod", "seeded_permutation")}
    return {}


def _validity_conditions(metric: str, construction: str, family: str) -> tuple[str, ...]:
    common = ["candidate_identifiers_preserved", "execution_configuration_preserved"]
    if metric in {"l1", "l2"}:
        if family == "affine":
            return tuple(common + ["positive_scale", "shared_translation"])
        return tuple(common + ["norm_isometry", "metric_domain_preserved"])
    if metric == "ip":
        return tuple(common + ["orthonormal_columns_or_identity", "positive_global_key_scale"])
    if metric == "cosine":
        return tuple(common + ["nonzero_vectors", "positive_query_scale", "positive_data_scales", "angle_preserved"])
    if metric == "hamming":
        return tuple(common + ["binary_vectors", "mask_dimension_matches", "xor_is_bijection"])
    if metric == "jaccard":
        return tuple(common + ["finite_set_universe", "relabeling_is_bijection"])
    return tuple(common)


def _key_map_template(metric: str, family: str) -> str:
    if metric in {"l1", "l2"} and family == "affine":
        return "z -> s * z, s > 0"
    if metric in {"l1", "l2"}:
        return "z -> z"
    if metric == "ip":
        return "z -> s_q * s_x * z, s_q,s_x > 0"
    if metric == "cosine":
        return "z -> z"
    if metric in {"hamming", "jaccard"}:
        return "z -> z"
    return "z -> z"


def _stress_tags(target: str, metric: str, construction: str, family: str) -> tuple[str, ...]:
    tags = [family, metric]
    if target == "qdrant" and metric == "l2" and ("padding" in construction or "translation" in construction):
        tags.extend(["precision", "exact_search"])
    if target == "milvus" and metric == "ip" and "scale" in construction:
        tags.extend(["rounding", "score_order"])
    if target == "weaviate" and metric == "cosine" and "scale" in construction:
        tags.extend(["quantized_rescore", "normalization"])
    if target == "faiss" and metric in {"hamming", "jaccard"}:
        tags.extend(["binary_index", "set_index"])
    if "householder" in construction or "rotation" in construction:
        tags.append("matrix_kernel")
    if "embedding" in construction or "padding" in construction:
        tags.append("dimension_change")
    return tuple(dict.fromkeys(tags))


def instance_catalog_payload() -> list[dict[str, object]]:
    return [
        {
            "target": spec.target,
            "metric": spec.metric,
            "construction": spec.construction,
            "family": spec.family,
            "parameter_domains": {key: list(value) for key, value in spec.parameter_domains.items()},
            "validity_conditions": list(spec.validity_conditions),
            "key_map_template": spec.key_map_template,
            "stress_tags": list(spec.stress_tags),
        }
        for spec in rpvt_instance_specs()
    ]
