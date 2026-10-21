from __future__ import annotations
import math
from dataclasses import dataclass
from vortex.rpvt.params import deterministic_rng
@dataclass(frozen=True)
class LinearMap:
    name: str
    matrix: list[list[float]]
    params: dict[str, object]
    @property
    def rows(self) -> int:
        return len(self.matrix)
    @property
    def cols(self) -> int:
        return len(self.matrix[0]) if self.matrix else 0
def apply_matrix(values, matrix: list[list[float]]) -> list[float]:
    vector = [float(value) for value in values]
    return [sum(row[index] * vector[index] for index in range(len(vector))) for row in matrix]
def identity(dimension: int) -> LinearMap:
    return LinearMap(
        name="identity",
        matrix=[[1.0 if row == col else 0.0 for col in range(dimension)] for row in range(dimension)],
        params={"dimension": dimension},
    )
def permutation_map(seed_id: str, construction: str, dimension: int) -> LinearMap:
    order = list(range(dimension))
    deterministic_rng(seed_id, construction).shuffle(order)
    matrix = [[1.0 if col == order[row] else 0.0 for col in range(dimension)] for row in range(dimension)]
    return LinearMap(name="permutation", matrix=matrix, params={"permutation": order})
def block_permutation_map(dimension: int, block_size: int = 2) -> LinearMap:
    order = list(range(dimension))
    for start in range(0, dimension - block_size + 1, block_size):
        block = order[start : start + block_size]
        order[start : start + block_size] = reversed(block)
    matrix = [[1.0 if col == order[row] else 0.0 for col in range(dimension)] for row in range(dimension)]
    return LinearMap(name="block_permutation", matrix=matrix, params={"permutation": order, "block_size": block_size})
def sign_flip_map(dimension: int, offset: int = 0) -> LinearMap:
    signs = [1.0 if (index + offset) % 2 == 0 else -1.0 for index in range(dimension)]
    matrix = [[signs[row] if row == col else 0.0 for col in range(dimension)] for row in range(dimension)]
    return LinearMap(name="sign_flip", matrix=matrix, params={"diagonal_signs": signs})
def seeded_sign_flip_map(seed_id: str, construction: str, dimension: int) -> LinearMap:
    rng = deterministic_rng(seed_id, construction)
    signs = [rng.choice((-1.0, 1.0)) for _ in range(dimension)]
    if all(sign == 1.0 for sign in signs):
        signs[0] = -1.0
    matrix = [[signs[row] if row == col else 0.0 for col in range(dimension)] for row in range(dimension)]
    return LinearMap(name="seeded_sign_flip", matrix=matrix, params={"diagonal_signs": signs})
def householder_map(seed_id: str, construction: str, dimension: int) -> LinearMap:
    if dimension == 0:
        return identity(0)
    rng = deterministic_rng(seed_id, construction)
    direction = [rng.choice((-1.0, 1.0)) for _ in range(dimension)]
    norm_sq = sum(value * value for value in direction)
    matrix = []
    for row in range(dimension):
        matrix_row = []
        for col in range(dimension):
            base = 1.0 if row == col else 0.0
            matrix_row.append(base - 2.0 * direction[row] * direction[col] / norm_sq)
        matrix.append(matrix_row)
    return LinearMap(name="householder", matrix=matrix, params={"direction": direction})
def two_dimensional_rotation_map(seed_id: str, construction: str, dimension: int) -> LinearMap:
    if dimension < 2:
        return identity(dimension)
    rng = deterministic_rng(seed_id, construction)
    angle = rng.choice((math.pi / 6.0, math.pi / 4.0, math.pi / 3.0))
    cos_value = math.cos(angle)
    sin_value = math.sin(angle)
    matrix = identity(dimension).matrix
    matrix[0][0] = cos_value
    matrix[0][1] = -sin_value
    matrix[1][0] = sin_value
    matrix[1][1] = cos_value
    return LinearMap(name="two_dimensional_rotation", matrix=matrix, params={"angle_radians": angle})
def block_rotation_map(seed_id: str, construction: str, dimension: int) -> LinearMap:
    matrix = identity(dimension).matrix
    rng = deterministic_rng(seed_id, construction)
    angles = []
    for start in range(0, dimension - 1, 2):
        angle = rng.choice((math.pi / 6.0, math.pi / 4.0, math.pi / 3.0))
        angles.append(angle)
        cos_value = math.cos(angle)
        sin_value = math.sin(angle)
        matrix[start][start] = cos_value
        matrix[start][start + 1] = -sin_value
        matrix[start + 1][start] = sin_value
        matrix[start + 1][start + 1] = cos_value
    return LinearMap(name="block_rotation", matrix=matrix, params={"angle_radians": angles})
def zero_embedding_map(dimension: int, extra: int) -> LinearMap:
    matrix = [[1.0 if row == col else 0.0 for col in range(dimension)] for row in range(dimension + extra)]
    return LinearMap(name="zero_embedding", matrix=matrix, params={"appended_dimensions": extra})
def is_orthonormal(matrix: list[list[float]], epsilon: float = 1e-9) -> bool:
    if not matrix:
        return True
    rows = len(matrix)
    cols = len(matrix[0])
    if rows != cols:
        return False
    for left in range(cols):
        for right in range(cols):
            dot = sum(matrix[row][left] * matrix[row][right] for row in range(rows))
            expected = 1.0 if left == right else 0.0
            if abs(dot - expected) > epsilon:
                return False
    return True
def has_orthonormal_columns(matrix: list[list[float]], epsilon: float = 1e-9) -> bool:
    if not matrix:
        return True
    rows = len(matrix)
    cols = len(matrix[0])
    for left in range(cols):
        for right in range(cols):
            dot = sum(matrix[row][left] * matrix[row][right] for row in range(rows))
            expected = 1.0 if left == right else 0.0
            if abs(dot - expected) > epsilon:
                return False
    return True
def matrix_summary(linear_map: LinearMap) -> dict[str, object]:
    return {
        "name": linear_map.name,
        "rows": linear_map.rows,
        "cols": linear_map.cols,
        "params": linear_map.params,
    }
