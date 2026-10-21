from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RPVTParams:
    construction: str
    values: dict[str, Any]


def deterministic_rng(seed_id: str, construction: str) -> random.Random:
    digest = hashlib.blake2s(f"{seed_id}:{construction}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def positive_scale(seed_id: str, construction: str, choices: tuple[float, ...] = (0.5, 1.25, 2.0, 4.0)) -> float:
    return deterministic_rng(seed_id, construction).choice(choices)


def signed_translation(seed_id: str, construction: str, dimension: int, magnitude: float = 0.25) -> list[float]:
    rng = deterministic_rng(seed_id, construction)
    return [rng.choice((-magnitude, magnitude)) for _ in range(dimension)]


def appended_dimension(seed_id: str, construction: str) -> int:
    return deterministic_rng(seed_id, construction).choice((1, 2, 3, 4, 8))


def appended_constant(seed_id: str, construction: str) -> float:
    return deterministic_rng(seed_id, construction).choice((-1.0, -0.5, 0.0, 0.5, 1.0))


def permutation(seed_id: str, construction: str, dimension: int) -> list[int]:
    order = list(range(dimension))
    deterministic_rng(seed_id, construction).shuffle(order)
    return order


def xor_mask(seed_id: str, construction: str, dimension: int) -> list[int]:
    rng = deterministic_rng(seed_id, construction)
    return [rng.randrange(2) for _ in range(dimension)]


def cyclic_relabel_offset(seed_id: str, construction: str, dimension: int) -> int:
    if dimension <= 1:
        return 0
    return deterministic_rng(seed_id, construction).randrange(1, dimension)
