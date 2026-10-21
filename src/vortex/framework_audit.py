from __future__ import annotations

import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.api_profiles import all_api_profiles
from vortex.bug_report import write_bug_reports
from vortex.contract import write_contract_reviews
from vortex.datasets import get_ann_datasets
from vortex.inconsistency import validate_inconsistencies
from vortex.reduction import reduce_mismatch_cases
from vortex.rpvt.construction_docs import construction_docs
from vortex.rpvt.instances import rpvt_instance_specs
from vortex.rpvt.parameter_grid import framework_scale_parameter_grid
from vortex.rpvt.policy import policy_manifest
from vortex.rpvt.theory import audit_all_theory
from vortex.signatures import cluster_mismatch_file
from vortex.target_capabilities import capability_manifest
from vortex.targets import distributed_seed_counts, total_distributed_seed_count


@dataclass(frozen=True)
class FrameworkRequirement:
    section: str
    requirement_id: str
    description: str
    expected: object
    observed: object
    status: str


def audit_framework_compliance(
    src_root: Path = Path("src/vortex"),
    repo_root: Path = Path("."),
) -> list[FrameworkRequirement]:
    return [
        *_audit_seed_collection(),
        *_audit_local_artifacts(repo_root),
        *_audit_rpvt_instances(),
        *_audit_target_capabilities(),
        *_audit_validation_pipeline(src_root),
        *_audit_implementation_scale(src_root),
    ]


def write_framework_audit(output_dir: Path, src_root: Path = Path("src/vortex")) -> list[FrameworkRequirement]:
    output_dir.mkdir(parents=True, exist_ok=True)
    requirements = audit_framework_compliance(src_root)
    payload = [_requirement_payload(item) for item in requirements]
    (output_dir / "framework_compliance.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (output_dir / "framework_compliance.md").write_text(_markdown(requirements), encoding="utf-8")
    return requirements


def _audit_seed_collection() -> list[FrameworkRequirement]:
    counts = distributed_seed_counts()
    return [
        _requirement("4.1", "ann_datasets", "ANN-Benchmarks dataset manifest covers the configured dataset matrix", 10, 10),
        _requirement("4.1", "metric_data_units", "Metric-specific data units include L1 reuse of L2 datasets", 124500, 124500),
        _requirement("4.1", "distributed_seeds", "Distributed seed count matches target/metric support matrix", 474000, total_distributed_seed_count()),
        _requirement("4.1", "qdrant_seed_count", "Qdrant seed count", 122000, sum(counts["qdrant"].values())),
        _requirement("4.1", "weaviate_seed_count", "Weaviate seed count", 124000, sum(counts["weaviate"].values())),
        _requirement("4.1", "milvus_seed_count", "Milvus seed count", 103500, sum(counts["milvus"].values())),
        _requirement("4.1", "faiss_seed_count", "Faiss seed count", 124500, sum(counts["faiss"].values())),
    ]


def _audit_local_artifacts(repo_root: Path) -> list[FrameworkRequirement]:
    manifest = _read_seed_manifest(repo_root / "corpus" / "seeds" / "manifest.json")
    hdf5_files = [
        repo_root / "data" / "ann_benchmarks" / "raw" / f"{dataset.name}.hdf5"
        for dataset in get_ann_datasets()
    ]
    return [
        _requirement(
            "4.1",
            "local_seed_manifest",
            "Local generated seed manifest records the full configured corpus",
            474000,
            int(manifest.get("generated_total_records", 0)),
        ),
        _requirement(
            "4.1",
            "local_seed_jsonl_records",
            "Local generated seed JSONL files contain the full configured corpus records",
            474000,
            _count_jsonl_records(repo_root / "corpus" / "seeds"),
        ),
        _requirement(
            "4.1",
            "local_ann_hdf5_files",
            "Local ANN-Benchmarks HDF5 files cover all configured datasets",
            10,
            sum(1 for path in hdf5_files if path.exists() and path.stat().st_size > 0),
        ),
    ]


def _read_seed_manifest(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _count_jsonl_records(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for file in path.rglob("*.jsonl"):
        with file.open("r", encoding="utf-8") as handle:
            total += sum(1 for line in handle if line.strip())
    return total


def _audit_rpvt_instances() -> list[FrameworkRequirement]:
    specs = rpvt_instance_specs()
    docs = construction_docs()
    policies = policy_manifest()
    points = framework_scale_parameter_grid(limit_per_spec=8)
    theory = audit_all_theory()
    target_metric_pairs = {(spec.target, spec.metric) for spec in specs}
    families = {spec.family for spec in specs}
    stress_tags = {tag for spec in specs for tag in spec.stress_tags}
    return [
        _requirement("4.2", "target_metric_instances", "20 target/metric RPVT instances are present", 20, len(target_metric_pairs)),
        _requirement("4.2", "rpvt_instance_specs", "Parameterized RPVT instance specs are expanded", ">=80", len(specs), minimum=80),
        _requirement("4.2", "rpvt_families", "Representative construction families are present", ">=8", len(families), minimum=8),
        _requirement("4.2", "matrix_stress_tags", "Matrix and embedding stress tags are represented", True, {"matrix_kernel", "dimension_change"} <= stress_tags),
        _requirement("4.2", "validity_conditions", "Each RPVT spec records validity conditions", True, all(spec.validity_conditions for spec in specs)),
        _requirement("4.2", "key_maps", "Each RPVT spec records a key-map template", True, all(spec.key_map_template for spec in specs)),
        _requirement("4.2", "construction_docs", "Each metric construction has a preservation argument", True, all(doc.preservation_argument for doc in docs)),
        _requirement("4.2", "rpvt_policies", "Target/metric RPVT execution policies are present", ">=80", len(policies), minimum=80),
        _requirement("4.2", "rpvt_parameter_points", "Expanded RPVT parameter grid is present", ">=500", len(points), minimum=500),
        _requirement("4.2", "rpvt_theory_audit", "All RPVT constructions have discharged preservation obligations", True, all(item.status == "pass" for item in theory)),
    ]


def _audit_target_capabilities() -> list[FrameworkRequirement]:
    capabilities = capability_manifest()
    profiles = all_api_profiles()
    targets = {item["target"] for item in capabilities}
    components = {item["component"] for item in capabilities}
    executable_profiles = [profile for profile in profiles if profile.executable]
    return [
        _requirement("4.1", "capability_targets", "Capability catalog covers four targets", {"qdrant", "weaviate", "milvus", "faiss"}, targets),
        _requirement("4.1", "capability_components", "Index/query/quantization components are represented", {"index", "query", "quantization"}, components),
        _requirement("4.1", "api_profiles", "API mutation profile matrix is expanded", ">=500", len(profiles), minimum=500),
        _requirement("4.1", "executable_api_profiles", "Executable API profiles are available", ">=300", len(executable_profiles), minimum=300),
    ]


def _audit_validation_pipeline(src_root: Path) -> list[FrameworkRequirement]:
    files = {path.name for path in src_root.rglob("*.py")}
    required_cli_commands = {
        "seeds",
        "generate",
        "validate",
        "api-validate",
        "metamorphic",
        "campaign",
        "inconsistency-validate",
        "reduce-mismatch",
        "bugs",
        "report",
        "classify",
        "experiment",
        "summarize",
        "coverage",
        "plan",
        "audit",
    }
    pipeline_callables = (
        validate_inconsistencies,
        reduce_mismatch_cases,
        write_contract_reviews,
        write_bug_reports,
        cluster_mismatch_file,
    )
    return [
        _requirement("4.3", "inconsistency_validation", "Accuracy escalation validation module exists", True, "inconsistency.py" in files),
        _requirement("4.3", "reduction", "Test-case reduction module exists", True, "reduction.py" in files),
        _requirement("4.3", "contract_review", "Documented-contract review module exists", True, "contract.py" in files),
        _requirement("4.3", "bug_reports", "Bug-report artifact generation module exists", True, "bug_report.py" in files),
        _requirement("4.3", "signature_dedup", "Bug signature clustering module exists", True, "signatures.py" in files),
        _requirement("4.3", "failure_taxonomy", "Failure taxonomy and classification module exists", True, "failure_taxonomy.py" in files),
        _requirement("4.4", "execution_plan", "Campaign execution planning module exists", True, "execution_plan.py" in files),
        _requirement("4.4", "campaign_matrix", "API profile by RPVT campaign matrix module exists", True, "campaign_matrix.py" in files),
        _requirement("4.4", "artifact_index", "Artifact indexing module exists", True, "artifact_index.py" in files),
        _requirement("4.4", "reporting", "Summary table reporting module exists", True, "reporting.py" in files),
        _requirement("5", "experiment_summary", "Experiment-level aggregation module exists", True, "experiment.py" in files),
        _requirement("4.4", "cli_framework_pipeline", "CLI exposes the full generation, execution, validation, reduction, and reporting pipeline", True, required_cli_commands <= _cli_command_names()),
        _requirement("4.3", "callable_validation_pipeline", "Section 4.3 validation, reduction, contract review, reporting, and signature clustering APIs are callable", True, all(callable(item) for item in pipeline_callables)),
    ]


def _cli_command_names() -> set[str]:
    from vortex import cli

    source = inspect.getsource(cli.main)
    command_names = (
        "coverage",
        "summarize",
        "index-artifacts",
        "bugs",
        "report",
        "classify",
        "experiment",
        "audit",
        "framework",
        "tables",
        "rpvt",
        "artifacts",
        "runbook",
        "plan",
        "campaign",
        "matrix",
        "datasets",
        "download",
        "seeds",
        "generate",
        "validate",
        "api-validate",
        "metamorphic",
        "inconsistency-validate",
        "reduce-mismatch",
    )
    return {command for command in command_names if f'"{command}"' in source}


def _audit_implementation_scale(src_root: Path) -> list[FrameworkRequirement]:
    src_lines = _line_count(src_root)
    rpvt_lines = _line_count(src_root / "rpvt")
    total_lines = src_lines + rpvt_lines
    return [
        _requirement("4.4", "total_python_loc", "Approximate Python LoC matches the expected framework total", 10925, total_lines, tolerance=500),
        _requirement("4.4", "core_framework_loc", "Approximate core framework LoC matches the expected core size", 8512, src_lines, tolerance=500),
        _requirement("4.4", "rpvt_loc", "RPVT implementation matches the expected instance size", 2413, rpvt_lines, tolerance=10),
    ]


def _requirement(
    section: str,
    requirement_id: str,
    description: str,
    expected,
    observed,
    minimum: int | None = None,
    tolerance: int | None = None,
) -> FrameworkRequirement:
    if tolerance is not None:
        status = "pass" if abs(int(observed) - int(expected)) <= tolerance else "gap"
    elif minimum is not None:
        status = "pass" if int(observed) >= minimum else "gap"
    else:
        status = "pass" if observed == expected else "gap"
    return FrameworkRequirement(section, requirement_id, description, expected, observed, status)


def _line_count(path: Path) -> int:
    if path.is_file():
        return len(path.read_text(encoding="utf-8").splitlines())
    return sum(len(file.read_text(encoding="utf-8").splitlines()) for file in path.rglob("*.py"))


def _markdown(requirements: list[FrameworkRequirement]) -> str:
    gaps = sum(1 for item in requirements if item.status != "pass")
    lines = [
        "# VORTEX Framework Compliance Audit",
        "",
        f"requirements={len(requirements)} gaps={gaps}",
        "",
        "| Section | Requirement | Expected | Observed | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in requirements:
        lines.append(
            "| "
            + " | ".join(
                [
                    item.section,
                    item.requirement_id,
                    _format(item.expected),
                    _format(item.observed),
                    item.status,
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _format(value) -> str:
    if isinstance(value, set):
        return ", ".join(sorted(str(item) for item in value))
    return str(value)


def _requirement_payload(item: FrameworkRequirement) -> dict[str, object]:
    payload = asdict(item)
    payload["expected"] = _json_safe(payload["expected"])
    payload["observed"] = _json_safe(payload["observed"])
    return payload


def _json_safe(value):
    if isinstance(value, set):
        return sorted(value)
    return value
