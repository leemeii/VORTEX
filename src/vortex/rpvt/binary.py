from __future__ import annotations

from vortex.materialize import MaterializedSeed
from vortex.rpvt.common import RPVTApplication, application, check
from vortex.rpvt.params import xor_mask


def bitwise_xor(seed: MaterializedSeed) -> RPVTApplication:
    mask = [(index + 1) % 2 for index in range(seed.vector_dimension)]
    return _xor_with_mask(seed, "bitwise_xor", mask)


def bitwise_xor_seeded(seed: MaterializedSeed) -> RPVTApplication:
    mask = xor_mask(seed.seed_id, "bitwise_xor_seeded", seed.vector_dimension)
    if not any(mask):
        mask[0] = 1
    return _xor_with_mask(seed, "bitwise_xor_seeded", mask)


def bitwise_xor_block(seed: MaterializedSeed) -> RPVTApplication:
    mask = [1 if (index // 4) % 2 == 0 else 0 for index in range(seed.vector_dimension)]
    return _xor_with_mask(seed, "bitwise_xor_block", mask)


def bitwise_xor_alternating(seed: MaterializedSeed) -> RPVTApplication:
    mask = [index % 2 for index in range(seed.vector_dimension)]
    return _xor_with_mask(seed, "bitwise_xor_alternating", mask)


def bitwise_xor_sparse(seed: MaterializedSeed) -> RPVTApplication:
    mask = [1 if index % 16 == 0 else 0 for index in range(seed.vector_dimension)]
    return _xor_with_mask(seed, "bitwise_xor_sparse", mask)


def _xor_with_mask(seed: MaterializedSeed, construction: str, mask: list[int]) -> RPVTApplication:
    return application(
        seed,
        construction=construction,
        dimension=seed.vector_dimension,
        query=[int(value) ^ mask[index] for index, value in enumerate(seed.query_vector)],
        vectors=[
            [int(value) ^ mask[index] for index, value in enumerate(vector)]
            for vector in seed.candidate_vectors
        ],
        params={"xor_mask": mask},
        validity_checks=(
            check("mask_dimension", len(mask) == seed.vector_dimension, f"mask_dimension={len(mask)}"),
            check("binary_mask", all(value in {0, 1} for value in mask), "mask values are bits"),
        ),
        key_map="z -> z",
    )
