from __future__ import annotations

import math


def ranking_key(metric: str, query, vector) -> float:
    normalized = metric.lower()
    if normalized == "l1":
        return -sum(abs(float(a) - float(b)) for a, b in zip(query, vector))
    if normalized == "l2":
        return -math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(query, vector)))
    if normalized == "ip":
        return sum(float(a) * float(b) for a, b in zip(query, vector))
    if normalized == "cosine":
        q_norm = math.sqrt(sum(float(value) ** 2 for value in query))
        v_norm = math.sqrt(sum(float(value) ** 2 for value in vector))
        if q_norm == 0.0 or v_norm == 0.0:
            raise ValueError("cosine requires nonzero query and data vectors")
        return sum(float(a) * float(b) for a, b in zip(query, vector)) / (q_norm * v_norm)
    if normalized == "hamming":
        if len(query) != len(vector):
            raise ValueError("hamming requires equal vector lengths")
        return -float(sum(int(a) != int(b) for a, b in zip(query, vector)))
    if normalized == "jaccard":
        query_set = set(int(value) for value in query)
        vector_set = set(int(value) for value in vector)
        union = query_set | vector_set
        if not union:
            raise ValueError("jaccard requires non-empty union")
        return len(query_set & vector_set) / len(union)
    raise ValueError(f"unsupported metric: {metric}")


def finite_vector(values) -> bool:
    try:
        return all(math.isfinite(float(value)) for value in values)
    except (TypeError, ValueError):
        return False
