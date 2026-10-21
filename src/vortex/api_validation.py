from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from vortex.seeds import SeedRecord
from vortex.target_capabilities import capabilities_for, capability_names
from vortex.targets import get_target


@dataclass(frozen=True)
class ApiValidationReport:
    seed_id: str
    target: str
    metric: str
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    normalized_index_kind: str
    normalized_quantization_kind: str
    executable_capabilities: tuple[str, ...]


@dataclass(frozen=True)
class ApiValidationSummary:
    total: int
    valid: int
    invalid: int
    error_categories: dict[str, int]
    target_metric_counts: dict[str, int]


def validate_seed_api_config(seed: SeedRecord) -> ApiValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    target = seed.target.lower()
    metric = seed.metric.lower()
    try:
        target_spec = get_target(target)
        if metric not in target_spec.metrics:
            errors.append(f"unsupported metric for target: {metric}")
    except ValueError:
        errors.append(f"unsupported target: {target}")

    index_kind = _normalized_index_kind(target, str(seed.index_config.get("kind", "unknown")))
    quant_kind = _normalized_quantization_kind(target, str(seed.quantization_config.get("kind", "none")))
    supported_index = set(capability_names(target, metric, "index"))
    supported_quant = set(capability_names(target, metric, "quantization"))
    supported_query = set(capability_names(target, metric, "query"))

    if not _is_supported_index(target, index_kind, supported_index):
        errors.append(f"unsupported index kind: {index_kind}")
    if quant_kind != "none" and quant_kind not in supported_quant:
        errors.append(f"unsupported quantization kind: {quant_kind}")
    errors.extend(_validate_query(seed, supported_query))
    errors.extend(_validate_cross_product(seed, index_kind, quant_kind))
    warnings.extend(_validate_parameter_ranges(seed, index_kind, quant_kind))
    executable = tuple(
        f"{capability.component}:{capability.name}"
        for capability in capabilities_for(target, metric, executable_only=True)
    )
    return ApiValidationReport(
        seed_id=seed.seed_id,
        target=target,
        metric=metric,
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        normalized_index_kind=index_kind,
        normalized_quantization_kind=quant_kind,
        executable_capabilities=executable,
    )


def validate_seed_api_configs(seeds: Iterable[SeedRecord]) -> ApiValidationSummary:
    total = 0
    valid = 0
    error_categories: Counter[str] = Counter()
    target_metric_counts: Counter[str] = Counter()
    for seed in seeds:
        total += 1
        target_metric_counts[f"{seed.target}/{seed.metric}"] += 1
        report = validate_seed_api_config(seed)
        if report.valid:
            valid += 1
        for error in report.errors:
            error_categories[_error_category(error)] += 1
    return ApiValidationSummary(
        total=total,
        valid=valid,
        invalid=total - valid,
        error_categories=dict(sorted(error_categories.items())),
        target_metric_counts=dict(sorted(target_metric_counts.items())),
    )


def write_api_validation_report(seeds: Iterable[SeedRecord], output_dir: Path) -> ApiValidationSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = [validate_seed_api_config(seed) for seed in seeds]
    summary = validate_seed_api_configs_from_reports(reports)
    (output_dir / "api_validation_summary.json").write_text(
        json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "api_validation_reports.jsonl").open("w", encoding="utf-8") as handle:
        for report in reports:
            handle.write(json.dumps(asdict(report), sort_keys=True) + "\n")
    return summary


def validate_seed_api_configs_from_reports(reports: Iterable[ApiValidationReport]) -> ApiValidationSummary:
    total = 0
    valid = 0
    error_categories: Counter[str] = Counter()
    target_metric_counts: Counter[str] = Counter()
    for report in reports:
        total += 1
        target_metric_counts[f"{report.target}/{report.metric}"] += 1
        if report.valid:
            valid += 1
        for error in report.errors:
            error_categories[_error_category(error)] += 1
    return ApiValidationSummary(
        total=total,
        valid=valid,
        invalid=total - valid,
        error_categories=dict(sorted(error_categories.items())),
        target_metric_counts=dict(sorted(target_metric_counts.items())),
    )


def _validate_query(seed: SeedRecord, supported_query: set[str]) -> list[str]:
    errors = []
    query = seed.query_config
    target = seed.target.lower()
    if query.get("filter") is not None:
        filter_capability = "where_filter" if target == "weaviate" else "scalar_filter" if target == "milvus" else "filter"
        if filter_capability not in supported_query:
            errors.append("unsupported query filter")
    if query.get("threshold") is not None:
        if target == "milvus" and "range_search" not in supported_query:
            errors.append("unsupported query threshold")
        elif target != "milvus" and "score_threshold" not in supported_query:
            errors.append("unsupported query threshold")
    if query.get("search_params") and "search_params" not in supported_query:
        tolerated = target in {"milvus", "faiss", "weaviate"}
        if not tolerated:
            errors.append("unsupported search params")
    return errors


def _validate_cross_product(seed: SeedRecord, index_kind: str, quant_kind: str) -> list[str]:
    target = seed.target.lower()
    metric = seed.metric.lower()
    errors = []
    if metric in {"hamming", "jaccard"} and quant_kind != "none":
        errors.append("binary or set metric cannot use dense quantization")
    if target == "milvus" and quant_kind in {"scalar", "product"} and index_kind == "hnsw":
        errors.append("milvus quantized IVF indexes cannot be combined with HNSW")
    if target == "faiss" and quant_kind == "product" and metric not in {"l2", "ip"}:
        errors.append("faiss product quantization is limited to l2/ip profiles")
    if target == "weaviate" and metric == "hamming" and quant_kind != "none":
        errors.append("weaviate hamming profile cannot use dense quantization")
    if target == "qdrant" and index_kind == "flat" and seed.query_config.get("search_params", {}).get("hnsw_ef"):
        errors.append("qdrant hnsw_ef requires hnsw index")
    return errors


def _validate_parameter_ranges(seed: SeedRecord, index_kind: str, quant_kind: str) -> list[str]:
    warnings = []
    params = seed.index_config.get("params", {})
    query_params = seed.query_config.get("search_params", {})
    quant_params = seed.quantization_config.get("params", {})
    if isinstance(params, dict) and "nlist" in params:
        sample_size = int(seed.candidate_sample.get("size", 0))
        if int(params["nlist"]) > max(sample_size, 1):
            warnings.append("nlist exceeds candidate sample and should be bounded before execution")
    if isinstance(query_params, dict) and "nprobe" in query_params:
        nprobe = int(query_params["nprobe"])
        nlist = int(params.get("nlist", nprobe)) if isinstance(params, dict) else nprobe
        if nprobe > nlist:
            warnings.append("nprobe exceeds nlist and will be clamped by adapters")
    if quant_kind == "product" and isinstance(quant_params, dict):
        segments = int(quant_params.get("segments", quant_params.get("m", 1)))
        if segments > 0 and seed.vector_dimension % segments != 0:
            warnings.append("product quantization segments do not divide vector dimension")
    if index_kind in {"hnsw", "binary_hnsw"} and isinstance(query_params, dict):
        ef = query_params.get("ef") or query_params.get("efSearch") or query_params.get("hnsw_ef")
        if isinstance(ef, int) and ef < seed.top_k:
            warnings.append("HNSW ef is smaller than top_k")
    return warnings


def _normalized_index_kind(target: str, kind: str) -> str:
    if target == "faiss" and kind.startswith("binary_"):
        return "binary"
    return kind


def _is_supported_index(target: str, index_kind: str, supported_index: set[str]) -> bool:
    if index_kind in supported_index:
        return True
    if target == "qdrant" and index_kind == "flat":
        return True
    if index_kind == "binary_flat" and ("binary" in supported_index or target in {"milvus", "weaviate"}):
        return True
    return False


def _normalized_quantization_kind(target: str, kind: str) -> str:
    if kind == "none":
        return "none"
    if target == "weaviate":
        return {"scalar": "sq", "product": "pq", "binary": "bq"}.get(kind, kind)
    return kind


def _error_category(error: str) -> str:
    if error.startswith("unsupported index kind"):
        return "unsupported index kind"
    if error.startswith("unsupported quantization kind"):
        return "unsupported quantization kind"
    if "filter" in error:
        return "unsupported query filter"
    if "threshold" in error:
        return "unsupported query threshold"
    if "quantization" in error:
        return "invalid quantization combination"
    return error
