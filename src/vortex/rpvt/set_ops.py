from __future__ import annotations

from collections.abc import Callable

from vortex.materialize import MaterializedSeed
from vortex.rpvt.common import RPVTApplication, application, check
from vortex.rpvt.params import cyclic_relabel_offset, permutation


def set_relabeling(seed: MaterializedSeed) -> RPVTApplication:
    return _relabel(seed, "set_relabeling", lambda value: (value + 1) % seed.vector_dimension)


def set_cyclic_relabeling(seed: MaterializedSeed) -> RPVTApplication:
    offset = cyclic_relabel_offset(seed.seed_id, "set_cyclic_relabeling", seed.vector_dimension)
    return _relabel(seed, "set_cyclic_relabeling", lambda value: (value + offset) % seed.vector_dimension)


def set_reverse_relabeling(seed: MaterializedSeed) -> RPVTApplication:
    return _relabel(seed, "set_reverse_relabeling", lambda value: seed.vector_dimension - 1 - value)


def set_affine_mod_relabeling(seed: MaterializedSeed) -> RPVTApplication:
    multiplier = _coprime_multiplier(seed.vector_dimension)
    offset = cyclic_relabel_offset(seed.seed_id, "set_affine_mod_relabeling", seed.vector_dimension)
    return _relabel(seed, "set_affine_mod_relabeling", lambda value: (multiplier * value + offset) % seed.vector_dimension)


def set_permutation_relabeling(seed: MaterializedSeed) -> RPVTApplication:
    order = permutation(seed.seed_id, "set_permutation_relabeling", seed.vector_dimension)
    return _relabel(seed, "set_permutation_relabeling", lambda value: order[value])


def _relabel(seed: MaterializedSeed, construction: str, mapping: Callable[[int], int]) -> RPVTApplication:
    def relabel(values):
        return [int(mapping(int(value))) for value in values]

    image = [int(mapping(value)) for value in range(seed.vector_dimension)]
    return application(
        seed,
        construction=construction,
        dimension=seed.vector_dimension,
        query=relabel(seed.query_vector),
        vectors=[relabel(vector) for vector in seed.candidate_vectors],
        params={"universe_size": seed.vector_dimension, "relabel_image": image},
        validity_checks=(
            check("bijection", sorted(image) == list(range(seed.vector_dimension)), "element relabeling is one-to-one"),
            check("dimension_preserved", seed.vector_dimension == len(image), "same universe size"),
        ),
        key_map="z -> z",
    )


def _coprime_multiplier(dimension: int) -> int:
    for candidate in (3, 5, 7, 11, 13):
        if _gcd(candidate, dimension) == 1:
            return candidate
    return 1


def _gcd(left: int, right: int) -> int:
    while right:
        left, right = right, left % right
    return abs(left)
