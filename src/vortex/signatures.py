from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BugSignature:
    signature_id: str
    target: str
    metric: str
    rpvt: str
    component: str
    symptom: str
    original_ordered_ids: tuple[int, ...]
    mutant_ordered_ids: tuple[int, ...]
    config_fingerprint: str


@dataclass(frozen=True)
class SignatureCluster:
    signature: BugSignature
    count: int
    seed_ids: tuple[str, ...]


def signature_from_payload(payload: dict[str, object]) -> BugSignature:
    target = str(payload.get("target", "unknown"))
    metric = str(payload.get("metric", "unknown"))
    rpvt = str(payload.get("rpvt", payload.get("rpvt_construction", "unknown")))
    original_ids = tuple(int(value) for value in payload.get("original_ordered_ids", []))
    mutant_ids = tuple(int(value) for value in payload.get("mutant_ordered_ids", []))
    component = _component(payload)
    symptom = _symptom(original_ids, mutant_ids)
    config_fingerprint = _config_fingerprint(payload)
    signature_id = _stable_digest(
        {
            "target": target,
            "metric": metric,
            "rpvt": rpvt,
            "component": component,
            "symptom": symptom,
            "config": config_fingerprint,
        }
    )
    return BugSignature(
        signature_id=signature_id,
        target=target,
        metric=metric,
        rpvt=rpvt,
        component=component,
        symptom=symptom,
        original_ordered_ids=original_ids,
        mutant_ordered_ids=mutant_ids,
        config_fingerprint=config_fingerprint,
    )


def cluster_mismatch_payloads(payloads: Iterable[dict[str, object]]) -> list[SignatureCluster]:
    grouped: dict[str, list[tuple[BugSignature, str]]] = defaultdict(list)
    for payload in payloads:
        signature = signature_from_payload(payload)
        grouped[signature.signature_id].append((signature, str(payload.get("seed_id", "unknown"))))
    clusters = []
    for signature_id, items in grouped.items():
        signature = items[0][0]
        seed_ids = tuple(sorted(seed_id for _, seed_id in items))
        clusters.append(SignatureCluster(signature=signature, count=len(items), seed_ids=seed_ids))
    clusters.sort(key=lambda cluster: (-cluster.count, cluster.signature.signature_id))
    return clusters


def cluster_mismatch_file(mismatch_file: Path, output_dir: Path) -> list[SignatureCluster]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = []
    with mismatch_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                payloads.append(json.loads(line))
    clusters = cluster_mismatch_payloads(payloads)
    with (output_dir / "signature_clusters.jsonl").open("w", encoding="utf-8") as handle:
        for cluster in clusters:
            handle.write(json.dumps(_cluster_payload(cluster), sort_keys=True) + "\n")
    summary = {
        "mismatches": len(payloads),
        "clusters": len(clusters),
        "largest_cluster": clusters[0].count if clusters else 0,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return clusters


def _component(payload: dict[str, object]) -> str:
    quantization = _config_kind(payload, "quantization_config")
    index = _config_kind(payload, "index_config")
    query = payload.get("query_config")
    if quantization != "none":
        return "quantization"
    if index not in {"flat", "binary_flat", "none", "unknown"}:
        return "indexing"
    if isinstance(query, dict):
        if query.get("filter") is not None:
            return "filter"
        if query.get("threshold") is not None:
            return "threshold"
    return "query_logic"


def _symptom(original_ids: tuple[int, ...], mutant_ids: tuple[int, ...]) -> str:
    if not original_ids or not mutant_ids:
        return "missing_result"
    if set(original_ids) == set(mutant_ids):
        return "order_change"
    if len(original_ids) != len(mutant_ids):
        return "cardinality_change"
    overlap = len(set(original_ids) & set(mutant_ids))
    if overlap == 0:
        return "disjoint_result"
    return "membership_change"


def _config_kind(payload: dict[str, object], key: str) -> str:
    config = payload.get(key)
    if isinstance(config, dict):
        return str(config.get("kind", "unknown"))
    trace = payload.get("trace")
    if isinstance(trace, list) and trace:
        config = trace[0].get(key)
        if isinstance(config, dict):
            return str(config.get("kind", "unknown"))
    return "unknown"


def _config_fingerprint(payload: dict[str, object]) -> str:
    trace = payload.get("trace")
    if isinstance(trace, list) and trace:
        payload = trace[0]
    relevant = {
        "index": payload.get("index_config"),
        "query": payload.get("query_config"),
        "quantization": payload.get("quantization_config"),
    }
    return _stable_digest(relevant)


def _stable_digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2s(data, digest_size=8).hexdigest()


def _cluster_payload(cluster: SignatureCluster) -> dict[str, object]:
    payload = asdict(cluster)
    payload["signature"] = asdict(cluster.signature)
    payload["seed_ids"] = list(cluster.seed_ids)
    return payload
