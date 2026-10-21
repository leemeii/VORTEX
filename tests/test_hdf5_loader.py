from pathlib import Path

import h5py
import numpy as np

from vortex.hdf5_loader import AnnHdf5Dataset


def test_hdf5_loader_reads_query_train_and_neighbors():
    path = _write_dense_fixture(Path("test_outputs/hdf5_loader/tiny.hdf5"))
    dataset = AnnHdf5Dataset(path)

    assert dataset.get_query(1) == [0.5, 0.25]
    assert dataset.get_train([2, 0]) == [[2.0, 2.0], [0.0, 0.0]]
    assert dataset.get_neighbor_ids(1, 2) == [2, 0]


def _write_dense_fixture(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("train", data=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32))
        handle.create_dataset("test", data=np.array([[0.0, 0.5], [0.5, 0.25]], dtype=np.float32))
        handle.create_dataset("neighbors", data=np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int64))
    return path
