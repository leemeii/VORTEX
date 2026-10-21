from pathlib import Path

import h5py
import numpy as np

from vortex.hdf5_loader import AnnHdf5Dataset


def test_hdf5_loader_reads_bool_bits_as_int_lists():
    path = Path("test_outputs/hdf5_bits/bits.hdf5")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("train", data=np.array([[True, False], [False, True]], dtype=np.bool_))
        handle.create_dataset("test", data=np.array([[True, True]], dtype=np.bool_))
        handle.create_dataset("neighbors", data=np.array([[1, 0]], dtype=np.int64))

    dataset = AnnHdf5Dataset(path)

    assert dataset.get_query(0) == [1, 1]
    assert dataset.get_train([1, 0]) == [[0, 1], [1, 0]]


def test_hdf5_loader_reads_sparse_set_rows():
    path = Path("test_outputs/hdf5_sparse/sparse.hdf5")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("train", data=np.array([1, 3, 2, 4, 6], dtype=np.int64))
        handle.create_dataset("size_train", data=np.array([2, 3], dtype=np.int32))
        handle.create_dataset("test", data=np.array([3, 5], dtype=np.int64))
        handle.create_dataset("size_test", data=np.array([2], dtype=np.int32))
        handle.create_dataset("neighbors", data=np.array([[0, 1]], dtype=np.int64))
        handle.attrs["dimension"] = 7

    dataset = AnnHdf5Dataset(path)

    assert dataset.get_query(0) == [3, 5]
    assert dataset.get_train([1, 0]) == [[2, 4, 6], [1, 3]]
    assert dataset.dimension() == 7
