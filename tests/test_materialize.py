from pathlib import Path

import h5py
import numpy as np

from vortex.materialize import materialize_seed
from vortex.seeds import SeedRecord


def test_materialize_seed_loads_query_and_candidate_vectors():
    raw_dir = Path("test_outputs/materialize/raw")
    _write_dense_fixture(raw_dir / "sift-128-euclidean.hdf5")
    record = _record()

    materialized = materialize_seed(record, raw_dir, candidate_count=3)

    assert materialized.seed_id == record.seed_id
    assert materialized.query_vector == [0.5, 0.25]
    assert materialized.candidate_ids == [2, 0, 1]
    assert materialized.candidate_vectors == [[2.0, 2.0], [0.0, 0.0], [1.0, 1.0]]


def _record() -> SeedRecord:
    return SeedRecord(
        seed_id="qdrant/l2/sift-128-euclidean/q000001/cfg000",
        target="qdrant",
        metric="l2",
        dataset="sift-128-euclidean",
        query_index=1,
        config_index=0,
        vector_dimension=2,
        vector_representation="dense_float",
        top_k=2,
        candidate_sample={"strategy": "deterministic_mixed_neighbors_random", "size": 3, "seed": 7},
        index_config={"kind": "flat", "params": {}},
        query_config={"filter": None, "threshold": None, "search_params": {}, "returned_fields": ["id"]},
        quantization_config={"kind": "none", "params": {}},
    )


def _write_dense_fixture(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("train", data=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float32))
        handle.create_dataset("test", data=np.array([[0.0, 0.5], [0.5, 0.25]], dtype=np.float32))
        handle.create_dataset("neighbors", data=np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int64))
    return path
