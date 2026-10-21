from __future__ import annotations
from vortex.materialize import MaterializedSeed
from vortex.rpvt.common import RPVTApplication, application, check
from vortex.rpvt.params import appended_constant, appended_dimension, permutation, positive_scale, signed_translation
def affine_similarity(seed: MaterializedSeed) -> RPVTApplication:
    translation = 0.5
    extra = 3
    return application(
        seed,
        construction="affine_similarity",
        dimension=seed.vector_dimension + extra,
        query=[float(value) for value in seed.query_vector] + [translation] * extra,
        vectors=[[float(value) for value in vector] + [translation] * extra for vector in seed.candidate_vectors],
        params={"scale": 1.0, "translation": translation, "appended_dimensions": extra},
        validity_checks=(
            check("positive_scale", True, "scale=1.0"),
            check("shared_translation", True, "same appended constants applied to query and all data vectors"),
        ),
        key_map="z -> z",
    )
def affine_zero_padding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "affine_zero_padding")
    return application(
        seed,
        construction="affine_zero_padding",
        dimension=seed.vector_dimension + extra,
        query=[float(value) for value in seed.query_vector] + [0.0] * extra,
        vectors=[[float(value) for value in vector] + [0.0] * extra for vector in seed.candidate_vectors],
        params={"appended_dimensions": extra, "appended_value": 0.0},
        validity_checks=(check("isometric_embedding", extra > 0, f"appended_dimensions={extra}"),),
        key_map="z -> z",
    )
def affine_constant_padding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "affine_constant_padding")
    constant = appended_constant(seed.seed_id, "affine_constant_padding")
    return application(
        seed,
        construction="affine_constant_padding",
        dimension=seed.vector_dimension + extra,
        query=[float(value) for value in seed.query_vector] + [constant] * extra,
        vectors=[[float(value) for value in vector] + [constant] * extra for vector in seed.candidate_vectors],
        params={"appended_dimensions": extra, "appended_value": constant},
        validity_checks=(check("shared_padding", extra > 0, "query and data receive identical appended coordinates"),),
        key_map="z -> z",
    )
def affine_positive_scale(seed: MaterializedSeed) -> RPVTApplication:
    scale = positive_scale(seed.seed_id, "affine_positive_scale")
    return application(
        seed,
        construction="affine_positive_scale",
        dimension=seed.vector_dimension,
        query=[scale * float(value) for value in seed.query_vector],
        vectors=[[scale * float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"scale": scale},
        validity_checks=(check("positive_scale", scale > 0.0, f"scale={scale}"),),
        key_map=f"z -> {scale} * z",
    )
def affine_translation(seed: MaterializedSeed) -> RPVTApplication:
    translation = signed_translation(seed.seed_id, "affine_translation", seed.vector_dimension, magnitude=0.5)
    return application(
        seed,
        construction="affine_translation",
        dimension=seed.vector_dimension,
        query=[float(value) + translation[index] for index, value in enumerate(seed.query_vector)],
        vectors=[
            [float(value) + translation[index] for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"translation": translation},
        validity_checks=(check("shared_translation", len(translation) == seed.vector_dimension, "same t applied to query/data"),),
        key_map="z -> z",
    )
def affine_permutation(seed: MaterializedSeed) -> RPVTApplication:
    order = permutation(seed.seed_id, "affine_permutation", seed.vector_dimension)
    return application(
        seed,
        construction="affine_permutation",
        dimension=seed.vector_dimension,
        query=_permute(seed.query_vector, order),
        vectors=[_permute(vector, order) for vector in seed.candidate_vectors],
        params={"permutation": order},
        validity_checks=(check("orthonormal_permutation", sorted(order) == list(range(seed.vector_dimension)), "permutation matrix"),),
        key_map="z -> z",
    )
def affine_sign_flip(seed: MaterializedSeed) -> RPVTApplication:
    signs = _signs(seed.vector_dimension)
    return application(
        seed,
        construction="affine_sign_flip",
        dimension=seed.vector_dimension,
        query=[signs[index] * float(value) for index, value in enumerate(seed.query_vector)],
        vectors=[
            [signs[index] * float(value) for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"diagonal_signs": signs},
        validity_checks=(check("orthonormal_diagonal", all(abs(value) == 1.0 for value in signs), "signed permutation diagonal"),),
        key_map="z -> z",
    )
def affine_block_swap(seed: MaterializedSeed) -> RPVTApplication:
    order = _block_swap_order(seed.vector_dimension)
    return application(
        seed,
        construction="affine_block_swap",
        dimension=seed.vector_dimension,
        query=_permute(seed.query_vector, order),
        vectors=[_permute(vector, order) for vector in seed.candidate_vectors],
        params={"permutation": order, "block_size": 2},
        validity_checks=(check("orthonormal_block_permutation", sorted(order) == list(range(seed.vector_dimension)), "block swap permutation"),),
        key_map="z -> z",
    )
def affine_scale_translate(seed: MaterializedSeed) -> RPVTApplication:
    scale = 1.5
    translation = _translation(seed.vector_dimension)
    return application(
        seed,
        construction="affine_scale_translate",
        dimension=seed.vector_dimension,
        query=[scale * float(value) + translation[index] for index, value in enumerate(seed.query_vector)],
        vectors=[
            [scale * float(value) + translation[index] for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"scale": scale, "translation": translation},
        validity_checks=(
            check("positive_scale", scale > 0.0, f"scale={scale}"),
            check("shared_translation", len(translation) == seed.vector_dimension, "same t applied to query/data"),
        ),
        key_map=f"z -> {scale} * z",
    )
def orthonormal_ip(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = 2.0
    data_scale = 2.0
    return application(
        seed,
        construction="orthonormal_ip",
        dimension=seed.vector_dimension + 3,
        query=[query_scale * float(value) for value in seed.query_vector] + [0.0] * 3,
        vectors=[[data_scale * float(value) for value in vector] + [0.0] * 3 for vector in seed.candidate_vectors],
        params={"query_scale": query_scale, "data_scale": data_scale, "appended_dimensions": 3},
        validity_checks=(
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scale", data_scale > 0.0, f"data_scale={data_scale}"),
            check("orthonormal_embedding", True, "zero-padded identity embedding"),
        ),
        key_map=f"z -> {query_scale * data_scale} * z",
    )
def orthonormal_ip_data_scale(seed: MaterializedSeed) -> RPVTApplication:
    data_scale = positive_scale(seed.seed_id, "orthonormal_ip_data_scale")
    return application(
        seed,
        construction="orthonormal_ip_data_scale",
        dimension=seed.vector_dimension,
        query=[float(value) for value in seed.query_vector],
        vectors=[[data_scale * float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"query_scale": 1.0, "data_scale": data_scale},
        validity_checks=(check("positive_data_scale", data_scale > 0.0, f"data_scale={data_scale}"),),
        key_map=f"z -> {data_scale} * z",
    )
def orthonormal_ip_both_scale(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = positive_scale(seed.seed_id, "orthonormal_ip_both_scale_query")
    data_scale = positive_scale(seed.seed_id, "orthonormal_ip_both_scale_data")
    return application(
        seed,
        construction="orthonormal_ip_both_scale",
        dimension=seed.vector_dimension,
        query=[query_scale * float(value) for value in seed.query_vector],
        vectors=[[data_scale * float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"query_scale": query_scale, "data_scale": data_scale},
        validity_checks=(
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scale", data_scale > 0.0, f"data_scale={data_scale}"),
        ),
        key_map=f"z -> {query_scale * data_scale} * z",
    )
def orthonormal_ip_permutation(seed: MaterializedSeed) -> RPVTApplication:
    order = permutation(seed.seed_id, "orthonormal_ip_permutation", seed.vector_dimension)
    return application(
        seed,
        construction="orthonormal_ip_permutation",
        dimension=seed.vector_dimension,
        query=_permute(seed.query_vector, order),
        vectors=[_permute(vector, order) for vector in seed.candidate_vectors],
        params={"permutation": order},
        validity_checks=(check("orthonormal_permutation", sorted(order) == list(range(seed.vector_dimension)), "shared permutation preserves dot product"),),
        key_map="z -> z",
    )
def orthonormal_ip_query_scale(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = 0.5
    return application(
        seed,
        construction="orthonormal_ip_query_scale",
        dimension=seed.vector_dimension,
        query=[query_scale * float(value) for value in seed.query_vector],
        vectors=[[float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"query_scale": query_scale, "data_scale": 1.0},
        validity_checks=(check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),),
        key_map=f"z -> {query_scale} * z",
    )
def orthonormal_ip_sign_flip(seed: MaterializedSeed) -> RPVTApplication:
    signs = _signs(seed.vector_dimension)
    return application(
        seed,
        construction="orthonormal_ip_sign_flip",
        dimension=seed.vector_dimension,
        query=[signs[index] * float(value) for index, value in enumerate(seed.query_vector)],
        vectors=[
            [signs[index] * float(value) for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"diagonal_signs": signs},
        validity_checks=(check("orthonormal_diagonal", True, "shared diagonal sign matrix preserves dot product"),),
        key_map="z -> z",
    )
def orthonormal_cosine(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = 2.0
    vectors = []
    for index, vector in enumerate(seed.candidate_vectors):
        scale = 2.0 + index
        vectors.append([scale * float(value) for value in vector] + [0.0] * 3)
    return application(
        seed,
        construction="orthonormal_cosine",
        dimension=seed.vector_dimension + 3,
        query=[query_scale * float(value) for value in seed.query_vector] + [0.0] * 3,
        vectors=vectors,
        params={"query_scale": query_scale, "data_scale_strategy": "2.0 + candidate_index", "appended_dimensions": 3},
        validity_checks=(
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scales", True, "all per-data scales are > 0"),
            check("orthonormal_embedding", True, "zero-padded identity embedding"),
        ),
        key_map="z -> z",
    )
def cosine_query_scale(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = positive_scale(seed.seed_id, "cosine_query_scale")
    return application(
        seed,
        construction="cosine_query_scale",
        dimension=seed.vector_dimension,
        query=[query_scale * float(value) for value in seed.query_vector],
        vectors=[[float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"query_scale": query_scale},
        validity_checks=(check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),),
        key_map="z -> z",
    )
def cosine_per_data_scale(seed: MaterializedSeed) -> RPVTApplication:
    vectors = []
    for index, vector in enumerate(seed.candidate_vectors):
        scale = 1.25 + (index % 7)
        vectors.append([scale * float(value) for value in vector])
    return application(
        seed,
        construction="cosine_per_data_scale",
        dimension=seed.vector_dimension,
        query=[float(value) for value in seed.query_vector],
        vectors=vectors,
        params={"data_scale_strategy": "1.25 + candidate_index_mod_7"},
        validity_checks=(check("positive_data_scales", True, "all generated data scales are > 0"),),
        key_map="z -> z",
    )
def cosine_permutation(seed: MaterializedSeed) -> RPVTApplication:
    order = permutation(seed.seed_id, "cosine_permutation", seed.vector_dimension)
    return application(
        seed,
        construction="cosine_permutation",
        dimension=seed.vector_dimension,
        query=_permute(seed.query_vector, order),
        vectors=[_permute(vector, order) for vector in seed.candidate_vectors],
        params={"permutation": order},
        validity_checks=(check("orthonormal_permutation", sorted(order) == list(range(seed.vector_dimension)), "shared permutation preserves angle"),),
        key_map="z -> z",
    )
def cosine_zero_padding(seed: MaterializedSeed) -> RPVTApplication:
    extra = appended_dimension(seed.seed_id, "cosine_zero_padding")
    return application(
        seed,
        construction="cosine_zero_padding",
        dimension=seed.vector_dimension + extra,
        query=[float(value) for value in seed.query_vector] + [0.0] * extra,
        vectors=[[float(value) for value in vector] + [0.0] * extra for vector in seed.candidate_vectors],
        params={"appended_dimensions": extra, "appended_value": 0.0},
        validity_checks=(check("orthonormal_embedding", extra > 0, "zero padding preserves cosine numerator and norms"),),
        key_map="z -> z",
    )
def cosine_global_rescale(seed: MaterializedSeed) -> RPVTApplication:
    query_scale = 0.75
    data_scale = 3.0
    return application(
        seed,
        construction="cosine_global_rescale",
        dimension=seed.vector_dimension,
        query=[query_scale * float(value) for value in seed.query_vector],
        vectors=[[data_scale * float(value) for value in vector] for vector in seed.candidate_vectors],
        params={"query_scale": query_scale, "data_scale": data_scale},
        validity_checks=(
            check("positive_query_scale", query_scale > 0.0, f"query_scale={query_scale}"),
            check("positive_data_scale", data_scale > 0.0, f"data_scale={data_scale}"),
        ),
        key_map="z -> z",
    )
def cosine_sign_flip(seed: MaterializedSeed) -> RPVTApplication:
    signs = _signs(seed.vector_dimension)
    return application(
        seed,
        construction="cosine_sign_flip",
        dimension=seed.vector_dimension,
        query=[signs[index] * float(value) for index, value in enumerate(seed.query_vector)],
        vectors=[
            [signs[index] * float(value) for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"diagonal_signs": signs},
        validity_checks=(check("orthonormal_diagonal", True, "shared sign flip preserves cosine"),),
        key_map="z -> z",
    )
def _translation(dimension: int) -> list[float]:
    return [0.25 if index % 2 == 0 else -0.25 for index in range(dimension)]
def _permute(values, order: list[int]) -> list[float]:
    return [float(values[index]) for index in order]
def _signs(dimension: int) -> list[float]:
    return [1.0 if index % 2 == 0 else -1.0 for index in range(dimension)]
def _block_swap_order(dimension: int) -> list[int]:
    order = list(range(dimension))
    for index in range(0, dimension - 1, 2):
        order[index], order[index + 1] = order[index + 1], order[index]
    return order
