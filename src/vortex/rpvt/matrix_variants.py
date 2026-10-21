from __future__ import annotations
from vortex.materialize import MaterializedSeed
from vortex.rpvt.common import RPVTApplication, application, check
from vortex.rpvt.linear import (
    apply_matrix,
    block_rotation_map,
    has_orthonormal_columns,
    householder_map,
    matrix_summary,
    seeded_sign_flip_map,
    two_dimensional_rotation_map,
    zero_embedding_map,
)
from vortex.rpvt.params import appended_dimension, positive_scale
def l2_householder(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = householder_map(seed.seed_id, "l2_householder", seed.vector_dimension)
    return _shared_orthonormal(seed, "l2_householder", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def l2_rotation_2d(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = two_dimensional_rotation_map(seed.seed_id, "l2_rotation_2d", seed.vector_dimension)
    return _shared_orthonormal(seed, "l2_rotation_2d", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def l2_block_rotation(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = block_rotation_map(seed.seed_id, "l2_block_rotation", seed.vector_dimension)
    return _shared_orthonormal(seed, "l2_block_rotation", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def l2_orthonormal_embedding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "l2_orthonormal_embedding")
    linear_map = zero_embedding_map(seed.vector_dimension, extra)
    return _shared_embedding(seed, "l2_orthonormal_embedding", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def l1_signed_permutation(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = seeded_sign_flip_map(seed.seed_id, "l1_signed_permutation", seed.vector_dimension)
    return _shared_orthonormal(seed, "l1_signed_permutation", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def ip_householder(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = householder_map(seed.seed_id, "ip_householder", seed.vector_dimension)
    return _shared_orthonormal(seed, "ip_householder", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def ip_rotation_2d(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = two_dimensional_rotation_map(seed.seed_id, "ip_rotation_2d", seed.vector_dimension)
    return _shared_orthonormal(seed, "ip_rotation_2d", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def ip_scaled_orthonormal_embedding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "ip_scaled_orthonormal_embedding")
    query_scale = positive_scale(seed.seed_id, "ip_scaled_orthonormal_embedding_query")
    data_scale = positive_scale(seed.seed_id, "ip_scaled_orthonormal_embedding_data")
    linear_map = zero_embedding_map(seed.vector_dimension, extra)
    query = [query_scale * value for value in apply_matrix(seed.query_vector, linear_map.matrix)]
    vectors = [[data_scale * value for value in apply_matrix(vector, linear_map.matrix)] for vector in seed.candidate_vectors]
    return application(
        seed,
        construction="ip_scaled_orthonormal_embedding",
        dimension=seed.vector_dimension + extra,
        query=query,
        vectors=vectors,
        params={
            "linear_map": matrix_summary(linear_map),
            "query_scale": query_scale,
            "data_scale": data_scale,
        },
        validity_checks=(
            check("orthonormal_columns", has_orthonormal_columns(linear_map.matrix), "U^T U = I"),
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scale", data_scale > 0.0, f"data_scale={data_scale}"),
        ),
        key_map=f"z -> {query_scale * data_scale} * z",
    )
def cosine_householder(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = householder_map(seed.seed_id, "cosine_householder", seed.vector_dimension)
    return _shared_orthonormal(seed, "cosine_householder", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def cosine_rotation_2d(seed: MaterializedSeed) -> RPVTApplication:
    linear_map = two_dimensional_rotation_map(seed.seed_id, "cosine_rotation_2d", seed.vector_dimension)
    return _shared_orthonormal(seed, "cosine_rotation_2d", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def cosine_orthonormal_embedding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "cosine_orthonormal_embedding")
    linear_map = zero_embedding_map(seed.vector_dimension, extra)
    return _shared_embedding(seed, "cosine_orthonormal_embedding", linear_map.matrix, matrix_summary(linear_map), "z -> z")
def cosine_scaled_embedding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "cosine_scaled_embedding")
    query_scale = positive_scale(seed.seed_id, "cosine_scaled_embedding_query")
    linear_map = zero_embedding_map(seed.vector_dimension, extra)
    query = [query_scale * value for value in apply_matrix(seed.query_vector, linear_map.matrix)]
    vectors = []
    scales = []
    for index, vector in enumerate(seed.candidate_vectors):
        data_scale = 1.0 + ((index % 5) + 1) * 0.5
        scales.append(data_scale)
        vectors.append([data_scale * value for value in apply_matrix(vector, linear_map.matrix)])
    return application(
        seed,
        construction="cosine_scaled_embedding",
        dimension=seed.vector_dimension + extra,
        query=query,
        vectors=vectors,
        params={"linear_map": matrix_summary(linear_map), "query_scale": query_scale, "data_scales": scales},
        validity_checks=(
            check("orthonormal_columns", has_orthonormal_columns(linear_map.matrix), "U^T U = I"),
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scales", all(scale > 0.0 for scale in scales), "all data scales > 0"),
        ),
        key_map="z -> z",
    )
def _shared_orthonormal(
    seed: MaterializedSeed,
    construction: str,
    matrix: list[list[float]],
    params: dict[str, object],
    key_map: str,
) -> RPVTApplication:
    return application(
        seed,
        construction=construction,
        dimension=seed.vector_dimension,
        query=apply_matrix(seed.query_vector, matrix),
        vectors=[apply_matrix(vector, matrix) for vector in seed.candidate_vectors],
        params={"linear_map": params},
        validity_checks=(check("orthonormal_matrix", has_orthonormal_columns(matrix), "shared U with U^T U = I"),),
        key_map=key_map,
    )
def _shared_embedding(
    seed: MaterializedSeed,
    construction: str,
    matrix: list[list[float]],
    params: dict[str, object],
    key_map: str,
) -> RPVTApplication:
    return application(
        seed,
        construction=construction,
        dimension=len(matrix),
        query=apply_matrix(seed.query_vector, matrix),
        vectors=[apply_matrix(vector, matrix) for vector in seed.candidate_vectors],
        params={"linear_map": params},
        validity_checks=(check("orthonormal_columns", has_orthonormal_columns(matrix), "embedding U satisfies U^T U = I"),),
        key_map=key_map,
    )
