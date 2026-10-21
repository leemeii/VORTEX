from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np


class AnnHdf5Dataset:
    def __init__(self, path: Path):
        self.path = path
        if not self.path.exists():
            raise FileNotFoundError(f"ANN-Benchmarks HDF5 file not found: {self.path}")

    def get_query(self, index: int) -> list[float]:
        with h5py.File(self.path, "r") as handle:
            if "size_test" in handle:
                return _sparse_row(handle["test"], handle["size_test"], index)
            return _to_float_list(handle["test"][index])

    def get_train(self, indices: Sequence[int]) -> list[list[float]]:
        with h5py.File(self.path, "r") as handle:
            if "size_train" in handle:
                return [_sparse_row(handle["train"], handle["size_train"], index) for index in indices]
            train = handle["train"]
            return [_to_float_list(train[index]) for index in indices]

    def get_neighbor_ids(self, query_index: int, count: int) -> list[int]:
        with h5py.File(self.path, "r") as handle:
            neighbors = handle["neighbors"][query_index][:count]
            return [int(value) for value in neighbors]

    def train_count(self) -> int:
        with h5py.File(self.path, "r") as handle:
            if "size_train" in handle:
                return int(handle["size_train"].shape[0])
            return int(handle["train"].shape[0])

    def dimension(self) -> int:
        with h5py.File(self.path, "r") as handle:
            if "dimension" in handle.attrs:
                return int(handle.attrs["dimension"])
            return int(handle["train"].shape[1])


def _to_float_list(values) -> list[float]:
    array = np.asarray(values)
    if array.dtype == np.bool_:
        return [int(value) for value in array]
    return [float(value) for value in values]


def _sparse_row(values, sizes, index: int) -> list[int]:
    start = int(np.sum(sizes[:index], dtype=np.int64))
    size = int(sizes[index])
    return [int(value) for value in values[start : start + size]]
