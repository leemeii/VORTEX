from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from vortex.rpvt.construction_docs import construction_docs
from vortex.rpvt.instance_runner import build_instance_runbook
from vortex.rpvt.policy import policy_manifest
from vortex.rpvt.theory import audit_metric_theory, theory_summary


def build_rpvt_export(target: str, metric: str, limit_per_spec: int | None = 8) -> dict[str, object]:
    policies = [policy for policy in policy_manifest(target, metric) if policy["metric"] == metric]
    docs = [asdict(doc) for doc in construction_docs() if doc.metric == metric]
    theory = audit_metric_theory(metric)
    runbook = build_instance_runbook(target, metric, limit_per_spec=limit_per_spec)
    return {
        "target": target,
        "metric": metric,
        "policies": policies,
        "construction_docs": docs,
        "theory": {
            "summary": theory_summary(theory),
            "audits": [asdict(item) for item in theory],
        },
        "runbook": _runbook_payload(runbook),
        "artifact_contract": artifact_contract(target, metric),
    }


def write_rpvt_export(output_dir: Path, target: str, metric: str, limit_per_spec: int | None = 8) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    export = build_rpvt_export(target, metric, limit_per_spec=limit_per_spec)
    (output_dir / "rpvt_export.json").write_text(json.dumps(export, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_jsonl(output_dir / "rpvt_policies.jsonl", export["policies"])
    _write_jsonl(output_dir / "rpvt_construction_docs.jsonl", export["construction_docs"])
    _write_jsonl(output_dir / "rpvt_theory.jsonl", export["theory"]["audits"])
    _write_jsonl(output_dir / "rpvt_runbook_instances.jsonl", export["runbook"]["instances"])
    return export


def artifact_contract(target: str, metric: str) -> dict[str, object]:
    return {
        "required_fields": [
            "seed_id",
            "target",
            "metric",
            "rpvt",
            "rpvt_params",
            "rpvt_key_map",
            "rpvt_validity_checks",
            "oracle_decision",
        ],
        "target": target,
        "metric": metric,
        "comparison_keys": comparison_keys(metric),
        "validation_stages": [
            "observed",
            "expanded_search",
            "rescored_quantization",
            "no_quantization",
            "exact_or_flat",
        ],
        "manual_review_inputs": [
            "translated_backend_config",
            "original_result_ids",
            "mutant_result_ids",
            "canonical_original_ids",
            "canonical_mutant_ids",
            "score_relation",
            "documented_contract_checklist",
        ],
    }


def comparison_keys(metric: str) -> dict[str, object]:
    if metric in {"l1", "l2", "hamming"}:
        return {"score_direction": "ascending distance in DBMS, descending normalized ranking key in oracle"}
    if metric in {"ip", "cosine", "jaccard"}:
        return {"score_direction": "descending similarity", "normalization": "oracle ranks larger keys first"}
    return {"score_direction": "unknown"}


def _runbook_payload(runbook) -> dict[str, object]:
    payload = asdict(runbook)
    payload["instances"] = [asdict(instance) for instance in runbook.instances]
    return payload


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
