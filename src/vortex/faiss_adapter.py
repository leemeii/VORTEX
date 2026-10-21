from __future__ import annotations

import numpy as np

from vortex.materialize import MaterializedSeed
from vortex.qdrant_adapter import QdrantSearchResult


class FaissAdapter:
    def run_seed(self, seed: MaterializedSeed) -> QdrantSearchResult:
        faiss = _import_faiss()
        if seed.metric in {"l2", "ip", "cosine", "l1"}:
            vectors, query = _dense_arrays(seed)
            if seed.metric == "cosine":
                faiss.normalize_L2(vectors)
                faiss.normalize_L2(query)
            index = _dense_index(faiss, seed, vectors)
        elif seed.metric == "hamming":
            packed_vectors = _pack_bits(seed.candidate_vectors, seed.vector_dimension)
            packed_query = _pack_bits([seed.query_vector], seed.vector_dimension)
            index = _binary_index(faiss, seed)
            index.add(packed_vectors)
            scores, indices = index.search(packed_query, seed.top_k)
            return _binary_result(seed, scores, indices, "faiss-binary-flat")
        elif seed.metric == "jaccard":
            scores, ordered_ids = _jaccard_search(seed)
            return QdrantSearchResult(
                ordered_ids=ordered_ids,
                scores=scores,
                raw={"metric": seed.metric, "index": "python-jaccard-faiss-compatible"},
            )
        else:
            raise ValueError(f"Faiss dense validation does not support metric: {seed.metric}")
        if hasattr(index, "is_trained") and not index.is_trained:
            index.train(vectors)
        index.add(vectors)
        _apply_faiss_search_params(index, seed)
        scores, indices = index.search(query, seed.top_k)
        ordered_ids = [int(seed.candidate_ids[int(index_value)]) for index_value in indices[0]]
        return QdrantSearchResult(
            ordered_ids=ordered_ids,
            scores=[float(score) for score in scores[0]],
            raw={"metric": seed.metric, "index": "faiss-flat"},
        )


def _import_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("faiss is required for Faiss validation") from exc
    return faiss


def _dense_arrays(seed: MaterializedSeed):
    return (
        np.asarray(seed.candidate_vectors, dtype="float32"),
        np.asarray([seed.query_vector], dtype="float32"),
    )


def _dense_index(faiss, seed: MaterializedSeed, vectors):
    metric_type = _faiss_metric_type(faiss, seed.metric)
    quantization_kind = seed.quantization_config.get("kind")
    if quantization_kind == "scalar":
        return _faiss_scalar_quantizer(faiss, seed, metric_type)
    if quantization_kind == "product":
        return _faiss_product_quantizer(faiss, seed, vectors, metric_type)

    kind = seed.index_config.get("kind")
    if kind == "ivf_flat" and seed.metric in {"l2", "ip"}:
        quantizer = _faiss_flat_index(faiss, seed.vector_dimension, metric_type)
        nlist = min(_int_param(seed.index_config, "nlist", 64), max(1, len(vectors)))
        return faiss.IndexIVFFlat(quantizer, seed.vector_dimension, nlist, metric_type)
    if kind == "hnsw" and seed.metric in {"l2", "ip"}:
        m = _int_param(seed.index_config, "M", 32)
        return faiss.IndexHNSWFlat(seed.vector_dimension, m, metric_type)
    if kind == "lsh" and hasattr(faiss, "IndexLSH"):
        nbits = _int_param(seed.index_config, "nbits", seed.vector_dimension * 2)
        return faiss.IndexLSH(seed.vector_dimension, nbits)
    return _faiss_flat_index(faiss, seed.vector_dimension, metric_type)


def _faiss_flat_index(faiss, dimension: int, metric_type: int):
    if metric_type == faiss.METRIC_INNER_PRODUCT:
        return faiss.IndexFlatIP(dimension)
    if metric_type == faiss.METRIC_L2:
        return faiss.IndexFlatL2(dimension)
    return faiss.IndexFlat(dimension, metric_type)


def _faiss_metric_type(faiss, metric: str) -> int:
    if metric in {"ip", "cosine"}:
        return faiss.METRIC_INNER_PRODUCT
    if metric == "l1":
        return faiss.METRIC_L1
    return faiss.METRIC_L2


def _faiss_scalar_quantizer(faiss, seed: MaterializedSeed, metric_type: int):
    params = seed.quantization_config.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    qtype_name = "QT_4bit" if int(params.get("bits", 8)) <= 4 else "QT_8bit"
    qtype = getattr(faiss.ScalarQuantizer, qtype_name, getattr(faiss.ScalarQuantizer, "QT_8bit"))
    return faiss.IndexScalarQuantizer(seed.vector_dimension, qtype, metric_type)


def _faiss_product_quantizer(faiss, seed: MaterializedSeed, vectors, metric_type: int):
    params = seed.quantization_config.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    segments = _valid_pq_segments(seed.vector_dimension, int(params.get("segments", 1)), len(vectors))
    nbits = int(params.get("nbits", 8))
    if seed.metric in {"l2", "ip"} and seed.index_config.get("kind") == "ivf_flat":
        quantizer = _faiss_flat_index(faiss, seed.vector_dimension, metric_type)
        nlist = min(_int_param(seed.index_config, "nlist", 64), max(1, len(vectors)))
        return faiss.IndexIVFPQ(quantizer, seed.vector_dimension, nlist, segments, nbits, metric_type)
    return faiss.IndexPQ(seed.vector_dimension, segments, nbits, metric_type)


def _valid_pq_segments(dimension: int, requested: int, train_count: int) -> int:
    segments = max(1, min(requested, dimension, train_count))
    while dimension % segments != 0 and segments > 1:
        segments -= 1
    return segments


def _int_param(config: dict[str, object], key: str, default: int) -> int:
    params = config.get("params")
    if not isinstance(params, dict):
        return default
    return int(params.get(key, default))


def _apply_faiss_search_params(index, seed: MaterializedSeed) -> None:
    params = seed.query_config.get("search_params")
    if not isinstance(params, dict):
        return
    if "nprobe" in params and hasattr(index, "nprobe"):
        index.nprobe = int(params["nprobe"])
    if "efSearch" in params and hasattr(index, "hnsw"):
        index.hnsw.efSearch = int(params["efSearch"])


def _binary_index(faiss, seed: MaterializedSeed):
    if seed.index_config.get("kind") == "binary_hnsw" and hasattr(faiss, "IndexBinaryHNSW"):
        params = seed.index_config.get("params")
        params = dict(params) if isinstance(params, dict) else {}
        return faiss.IndexBinaryHNSW(seed.vector_dimension, int(params.get("M", 32)))
    if seed.index_config.get("kind") == "binary_ivf" and hasattr(faiss, "IndexBinaryIVF"):
        params = seed.index_config.get("params")
        params = dict(params) if isinstance(params, dict) else {}
        quantizer = faiss.IndexBinaryFlat(seed.vector_dimension)
        nlist = min(int(params.get("nlist", 64)), max(1, len(seed.candidate_ids)))
        return faiss.IndexBinaryIVF(quantizer, seed.vector_dimension, nlist)
    if seed.index_config.get("kind") == "binary_hash" and hasattr(faiss, "IndexBinaryHash"):
        params = seed.index_config.get("params")
        params = dict(params) if isinstance(params, dict) else {}
        return faiss.IndexBinaryHash(seed.vector_dimension, int(params.get("nbits", 32)))
    if seed.index_config.get("kind") == "binary_multihash" and hasattr(faiss, "IndexBinaryMultiHash"):
        params = seed.index_config.get("params")
        params = dict(params) if isinstance(params, dict) else {}
        return faiss.IndexBinaryMultiHash(seed.vector_dimension, int(params.get("nhash", 8)), int(params.get("b", 32)))
    return faiss.IndexBinaryFlat(seed.vector_dimension)


def _pack_bits(vectors: list[list[int]], dimension: int):
    array = np.asarray(vectors, dtype="uint8")
    packed = np.packbits(array, axis=1)
    expected_width = (dimension + 7) // 8
    return np.ascontiguousarray(packed[:, :expected_width])


def _binary_result(seed: MaterializedSeed, scores, indices, index_name: str) -> QdrantSearchResult:
    return QdrantSearchResult(
        ordered_ids=[int(seed.candidate_ids[int(index_value)]) for index_value in indices[0]],
        scores=[float(score) for score in scores[0]],
        raw={"metric": seed.metric, "index": index_name},
    )


def _jaccard_search(seed: MaterializedSeed) -> tuple[list[float], list[int]]:
    query = set(int(value) for value in seed.query_vector)
    rows = []
    for candidate_id, vector in zip(seed.candidate_ids, seed.candidate_vectors):
        candidate = set(int(value) for value in vector)
        union = query | candidate
        score = 0.0 if not union else len(query & candidate) / len(union)
        rows.append((score, int(candidate_id)))
    rows.sort(key=lambda item: (-item[0], item[1]))
    selected = rows[: seed.top_k]
    return [float(score) for score, _ in selected], [candidate_id for _, candidate_id in selected]
