from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from vortex.materialize import MaterializedSeed
from vortex.rpvt.common import RPVTApplication
from vortex.rpvt.binary import bitwise_xor, bitwise_xor_alternating, bitwise_xor_block, bitwise_xor_seeded, bitwise_xor_sparse
from vortex.rpvt.dense import (
    affine_constant_padding,
    affine_permutation,
    affine_positive_scale,
    affine_scale_translate,
    affine_sign_flip,
    affine_similarity,
    affine_block_swap,
    affine_translation,
    affine_zero_padding,
    cosine_global_rescale,
    cosine_per_data_scale,
    cosine_permutation,
    cosine_query_scale,
    cosine_sign_flip,
    cosine_zero_padding,
    orthonormal_cosine,
    orthonormal_ip,
    orthonormal_ip_both_scale,
    orthonormal_ip_data_scale,
    orthonormal_ip_permutation,
    orthonormal_ip_query_scale,
    orthonormal_ip_sign_flip,
)
from vortex.rpvt.matrix_variants import (
    cosine_householder,
    cosine_orthonormal_embedding,
    cosine_rotation_2d,
    cosine_scaled_embedding,
    ip_householder,
    ip_rotation_2d,
    ip_scaled_orthonormal_embedding,
    l1_signed_permutation,
    l2_block_rotation,
    l2_householder,
    l2_orthonormal_embedding,
    l2_rotation_2d,
)
from vortex.rpvt.set_ops import (
    set_affine_mod_relabeling,
    set_cyclic_relabeling,
    set_permutation_relabeling,
    set_relabeling,
    set_reverse_relabeling,
)


@dataclass(frozen=True)
class RPVTSpec:
    target: str
    metric: str
    construction: str


_TARGET_METRICS = {
    "qdrant": ("l1", "l2", "cosine", "ip"),
    "weaviate": ("l1", "l2", "cosine", "ip", "hamming"),
    "milvus": ("l2", "ip", "cosine", "hamming", "jaccard"),
    "faiss": ("l1", "l2", "ip", "cosine", "hamming", "jaccard"),
}


_METRIC_CONSTRUCTIONS = {
    "l1": (
        "affine_similarity",
        "affine_scale_translate",
        "affine_positive_scale",
        "affine_translation",
        "affine_permutation",
        "affine_sign_flip",
        "affine_block_swap",
        "l1_signed_permutation",
        "affine_zero_padding",
        "affine_constant_padding",
    ),
    "l2": (
        "affine_similarity",
        "affine_scale_translate",
        "affine_positive_scale",
        "affine_translation",
        "affine_permutation",
        "affine_sign_flip",
        "affine_block_swap",
        "l2_householder",
        "l2_rotation_2d",
        "l2_block_rotation",
        "l2_orthonormal_embedding",
        "affine_zero_padding",
        "affine_constant_padding",
    ),
    "ip": (
        "orthonormal_ip",
        "orthonormal_ip_query_scale",
        "orthonormal_ip_data_scale",
        "orthonormal_ip_both_scale",
        "orthonormal_ip_permutation",
        "orthonormal_ip_sign_flip",
        "ip_householder",
        "ip_rotation_2d",
        "ip_scaled_orthonormal_embedding",
    ),
    "cosine": (
        "orthonormal_cosine",
        "cosine_global_rescale",
        "cosine_query_scale",
        "cosine_per_data_scale",
        "cosine_permutation",
        "cosine_zero_padding",
        "cosine_sign_flip",
        "cosine_householder",
        "cosine_rotation_2d",
        "cosine_orthonormal_embedding",
        "cosine_scaled_embedding",
    ),
    "hamming": (
        "bitwise_xor",
        "bitwise_xor_block",
        "bitwise_xor_seeded",
        "bitwise_xor_alternating",
        "bitwise_xor_sparse",
    ),
    "jaccard": (
        "set_relabeling",
        "set_reverse_relabeling",
        "set_cyclic_relabeling",
        "set_affine_mod_relabeling",
        "set_permutation_relabeling",
    ),
}


_TARGET_POLICY = {
    ("qdrant", "l2"): (
        "affine_similarity",
        "affine_zero_padding",
        "affine_constant_padding",
        "affine_translation",
        "affine_positive_scale",
        "affine_permutation",
        "affine_sign_flip",
        "affine_block_swap",
        "l2_householder",
        "l2_rotation_2d",
        "l2_block_rotation",
        "l2_orthonormal_embedding",
        "affine_scale_translate",
    ),
    ("milvus", "ip"): (
        "orthonormal_ip",
        "orthonormal_ip_query_scale",
        "orthonormal_ip_data_scale",
        "orthonormal_ip_both_scale",
        "orthonormal_ip_permutation",
        "orthonormal_ip_sign_flip",
        "ip_householder",
        "ip_rotation_2d",
        "ip_scaled_orthonormal_embedding",
    ),
    ("weaviate", "cosine"): (
        "orthonormal_cosine",
        "cosine_global_rescale",
        "cosine_query_scale",
        "cosine_per_data_scale",
        "cosine_permutation",
        "cosine_zero_padding",
        "cosine_sign_flip",
        "cosine_householder",
        "cosine_rotation_2d",
        "cosine_orthonormal_embedding",
        "cosine_scaled_embedding",
    ),
    ("faiss", "hamming"): (
        "bitwise_xor",
        "bitwise_xor_seeded",
        "bitwise_xor_block",
        "bitwise_xor_alternating",
        "bitwise_xor_sparse",
    ),
    ("faiss", "jaccard"): (
        "set_relabeling",
        "set_reverse_relabeling",
        "set_cyclic_relabeling",
        "set_affine_mod_relabeling",
        "set_permutation_relabeling",
    ),
}


_TRANSFORMERS: dict[str, Callable[[MaterializedSeed], RPVTApplication]] = {
    "affine_similarity": affine_similarity,
    "affine_scale_translate": affine_scale_translate,
    "affine_positive_scale": affine_positive_scale,
    "affine_translation": affine_translation,
    "affine_permutation": affine_permutation,
    "affine_sign_flip": affine_sign_flip,
    "affine_block_swap": affine_block_swap,
    "l1_signed_permutation": l1_signed_permutation,
    "affine_zero_padding": affine_zero_padding,
    "affine_constant_padding": affine_constant_padding,
    "orthonormal_ip": orthonormal_ip,
    "orthonormal_ip_query_scale": orthonormal_ip_query_scale,
    "orthonormal_ip_data_scale": orthonormal_ip_data_scale,
    "orthonormal_ip_both_scale": orthonormal_ip_both_scale,
    "orthonormal_ip_permutation": orthonormal_ip_permutation,
    "orthonormal_ip_sign_flip": orthonormal_ip_sign_flip,
    "ip_householder": ip_householder,
    "ip_rotation_2d": ip_rotation_2d,
    "ip_scaled_orthonormal_embedding": ip_scaled_orthonormal_embedding,
    "orthonormal_cosine": orthonormal_cosine,
    "cosine_global_rescale": cosine_global_rescale,
    "cosine_query_scale": cosine_query_scale,
    "cosine_per_data_scale": cosine_per_data_scale,
    "cosine_permutation": cosine_permutation,
    "cosine_zero_padding": cosine_zero_padding,
    "cosine_sign_flip": cosine_sign_flip,
    "cosine_householder": cosine_householder,
    "cosine_rotation_2d": cosine_rotation_2d,
    "cosine_orthonormal_embedding": cosine_orthonormal_embedding,
    "cosine_scaled_embedding": cosine_scaled_embedding,
    "l2_householder": l2_householder,
    "l2_rotation_2d": l2_rotation_2d,
    "l2_block_rotation": l2_block_rotation,
    "l2_orthonormal_embedding": l2_orthonormal_embedding,
    "bitwise_xor": bitwise_xor,
    "bitwise_xor_block": bitwise_xor_block,
    "bitwise_xor_seeded": bitwise_xor_seeded,
    "bitwise_xor_alternating": bitwise_xor_alternating,
    "bitwise_xor_sparse": bitwise_xor_sparse,
    "set_relabeling": set_relabeling,
    "set_reverse_relabeling": set_reverse_relabeling,
    "set_cyclic_relabeling": set_cyclic_relabeling,
    "set_affine_mod_relabeling": set_affine_mod_relabeling,
    "set_permutation_relabeling": set_permutation_relabeling,
}


def rpvt_registry() -> dict[tuple[str, str], RPVTSpec]:
    return {
        (target, metric): RPVTSpec(target, metric, rpvt_variants(metric, target=target)[0])
        for target, metrics in _TARGET_METRICS.items()
        for metric in metrics
    }


def rpvt_variants(metric: str, target: str | None = None) -> tuple[str, ...]:
    normalized = metric.lower()
    if normalized not in _METRIC_CONSTRUCTIONS:
        raise ValueError(f"unsupported metric: {metric}")
    if target is not None and (target.lower(), normalized) in _TARGET_POLICY:
        return _TARGET_POLICY[(target.lower(), normalized)]
    return _METRIC_CONSTRUCTIONS[normalized]


def apply_rpvt(seed: MaterializedSeed, construction: str | None = None) -> MaterializedSeed:
    return apply_rpvt_instance(seed, construction=construction).mutant


def apply_rpvt_instance(seed: MaterializedSeed, construction: str | None = None) -> RPVTApplication:
    registry = rpvt_registry()
    key = (seed.target, seed.metric)
    if key not in registry:
        raise ValueError(f"no RPVT instance registered for {seed.target}/{seed.metric}")
    selected = construction or registry[key].construction
    if selected not in rpvt_variants(seed.metric, target=seed.target):
        raise ValueError(f"RPVT construction {selected} does not support metric {seed.metric}")
    result = _TRANSFORMERS[selected](seed)
    failed = [item.condition for item in result.validity_checks if not item.passed]
    if failed:
        raise ValueError(f"invalid RPVT parameters for {selected}: {', '.join(failed)}")
    return result
