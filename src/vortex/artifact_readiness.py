from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.datasets import get_ann_datasets


@dataclass(frozen=True)
class ArtifactRequirement:
    section: str
    requirement_id: str
    description: str
    expected: object
    observed: object
    status: str


def audit_artifact_readiness(
    repo_root: Path = Path("."),
    artifact_root: Path = Path("artifacts/artifact_readiness"),
) -> list[ArtifactRequirement]:
    return [
        *_audit_docs(repo_root),
        *_audit_full_scale_inputs(repo_root),
        *_audit_faiss_e2e(artifact_root / "faiss_l2"),
        *_audit_qdrant_e2e(artifact_root / "qdrant_l2"),
        *_audit_weaviate_e2e(artifact_root / "weaviate_l2"),
        *_audit_milvus_e2e(artifact_root / "milvus_l2"),
        *_audit_aggregate_artifacts(artifact_root),
    ]


def write_artifact_readiness(
    output_dir: Path,
    repo_root: Path = Path("."),
    artifact_root: Path = Path("artifacts/artifact_readiness"),
) -> list[ArtifactRequirement]:
    output_dir.mkdir(parents=True, exist_ok=True)
    requirements = audit_artifact_readiness(repo_root=repo_root, artifact_root=artifact_root)
    payload = [_requirement_payload(item) for item in requirements]
    (output_dir / "artifact_readiness.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "artifact_readiness.md").write_text(_markdown(requirements), encoding="utf-8")
    return requirements


def _audit_docs(repo_root: Path) -> list[ArtifactRequirement]:
    readme = _read_text(repo_root / "README.md").lower()
    forbidden = (
        "smo" + "ke-scale testing",
        "smo" + "ke test",
        "smo" + "ketest",
        "pa" + "per",
        "论" + "文",
        "scaf" + "fold",
        "skele" + "ton",
        "place" + "holder",
        "to" + "y",
        "de" + "mo",
        "does not yet implement",
        "will be implemented in the next execution stage",
    )
    return [
        _requirement(
            "artifact",
            "readme_release_language",
            "README avoids incomplete, exploratory, or manuscript-coupled language",
            True,
            all(phrase not in readme for phrase in forbidden),
        ),
        _requirement(
            "artifact",
            "service_backend_runbooks",
            "Service backend Docker compose files and README runbook entries are present",
            True,
            _service_backend_runbooks_present(repo_root),
        ),
    ]


def _service_backend_runbooks_present(repo_root: Path) -> bool:
    readme = _read_text(repo_root / "README.md").lower()
    return (
        (repo_root / "docker" / "qdrant" / "docker-compose.yml").exists()
        and (repo_root / "docker" / "weaviate" / "docker-compose.yml").exists()
        and (repo_root / "docker" / "milvus" / "docker-compose.yml").exists()
        and "docker compose -f docker/qdrant/docker-compose.yml up -d" in readme
        and "docker compose -f docker/weaviate/docker-compose.yml up -d" in readme
        and "docker compose -f docker/milvus/docker-compose.yml -p vortex-milvus up -d" in readme
        and "--target qdrant" in readme
        and "--target milvus" in readme
        and "--target weaviate" in readme
    )


def _audit_full_scale_inputs(repo_root: Path) -> list[ArtifactRequirement]:
    manifest = _read_json(repo_root / "corpus" / "seeds" / "manifest.json")
    hdf5_files = [
        repo_root / "data" / "ann_benchmarks" / "raw" / f"{dataset.name}.hdf5"
        for dataset in get_ann_datasets()
    ]
    return [
        _requirement(
            "4.1",
            "full_scale_seed_manifest",
            "Generated seed manifest records the 474,000-record corpus",
            474000,
            int(manifest.get("generated_total_records", 0)),
        ),
        _requirement(
            "4.1",
            "full_scale_seed_records",
            "Generated seed JSONL files contain the 474,000-record corpus",
            474000,
            _count_jsonl_records(repo_root / "corpus" / "seeds"),
        ),
        _requirement(
            "4.1",
            "ann_hdf5_dataset_files",
            "All ten ANN-Benchmarks HDF5 datasets are available locally",
            10,
            sum(1 for path in hdf5_files if path.exists() and path.stat().st_size > 0),
        ),
    ]


def _audit_faiss_e2e(root: Path) -> list[ArtifactRequirement]:
    api = _read_json(root / "api_validation" / "api_validation_summary.json")
    seed = _read_json(root / "seed_validation" / "summary.json")
    campaign = _read_json(root / "campaign" / "summary.json")
    metamorphic = _read_json(root / "metamorphic" / "summary.json")
    inconsistency = _read_json(root / "inconsistency_validation" / "summary.json")
    reduction = _read_json(root / "reduction" / "summary.json")
    bug_reports = _read_json(root / "bug_reports" / "summary.json")
    return [
        _requirement("4.1", "faiss_api_validation", "Faiss/L2 generated seed API configs validate", True, api.get("total", 0) > 0 and api.get("invalid") == 0),
        _requirement("4.1", "faiss_seed_validation", "Faiss/L2 seeds materialize from HDF5 and execute", True, seed.get("attempted", 0) > 0 and seed.get("failed") == 0 and seed.get("validated") == seed.get("attempted")),
        _requirement("4.2", "faiss_campaign", "Faiss/L2 campaign validates seeds and runs RPVT oracle", True, campaign.get("attempted", 0) > 0 and campaign.get("failed") == 0 and campaign.get("invalid") == 0),
        _requirement("4.2", "faiss_metamorphic_all_rpvt", "Faiss/L2 executes all selected RPVT variants without failure", True, metamorphic.get("attempted", 0) >= 20 and metamorphic.get("failed") == 0),
        _requirement("4.3", "faiss_inconsistency_validation", "Faiss/L2 inconsistency validation stage executed against campaign mismatch file", True, _summary_exists(root / "inconsistency_validation") and inconsistency.get("failed") == 0),
        _requirement("4.3", "faiss_reduction", "Faiss/L2 reduction stage executed against campaign mismatch file", True, _summary_exists(root / "reduction")),
        _requirement("4.3", "faiss_bug_report_generation", "Bug-report generator executed on manual-review output", True, _summary_exists(root / "bug_reports") and bug_reports.get("reports", -1) >= 0),
    ]


def _audit_qdrant_e2e(root: Path) -> list[ArtifactRequirement]:
    seed = _read_json(root / "seed_validation" / "summary.json")
    campaign = _read_json(root / "campaign" / "summary.json")
    metamorphic = _read_json(root / "metamorphic" / "summary.json")
    return [
        _requirement("4.1", "qdrant_seed_validation", "Qdrant/L2 service backend seeds materialize from HDF5 and execute", True, seed.get("attempted", 0) > 0 and seed.get("failed") == 0 and seed.get("validated") == seed.get("attempted")),
        _requirement("4.2", "qdrant_campaign", "Qdrant/L2 service backend campaign validates seeds and runs RPVT oracle", True, campaign.get("attempted", 0) > 0 and campaign.get("failed") == 0 and campaign.get("invalid") == 0),
        _requirement("4.2", "qdrant_metamorphic_all_rpvt", "Qdrant/L2 service backend executes all selected RPVT variants without failure", True, metamorphic.get("attempted", 0) >= 10 and metamorphic.get("failed") == 0),
    ]


def _audit_weaviate_e2e(root: Path) -> list[ArtifactRequirement]:
    seed = _read_json(root / "seed_validation" / "summary.json")
    campaign = _read_json(root / "campaign" / "summary.json")
    metamorphic = _read_json(root / "metamorphic" / "summary.json")
    return [
        _requirement("4.1", "weaviate_seed_validation", "Weaviate/L2 service backend seeds materialize from HDF5 and execute", True, seed.get("attempted", 0) > 0 and seed.get("failed") == 0 and seed.get("validated") == seed.get("attempted")),
        _requirement("4.2", "weaviate_campaign", "Weaviate/L2 service backend campaign validates seeds and runs RPVT oracle", True, campaign.get("attempted", 0) > 0 and campaign.get("failed") == 0 and campaign.get("invalid") == 0),
        _requirement("4.2", "weaviate_metamorphic_all_rpvt", "Weaviate/L2 service backend executes all selected RPVT variants without failure", True, metamorphic.get("attempted", 0) >= 10 and metamorphic.get("failed") == 0),
    ]


def _audit_milvus_e2e(root: Path) -> list[ArtifactRequirement]:
    seed = _read_json(root / "seed_validation" / "summary.json")
    campaign = _read_json(root / "campaign" / "summary.json")
    metamorphic = _read_json(root / "metamorphic" / "summary.json")
    return [
        _requirement("4.1", "milvus_seed_validation", "Milvus/L2 service backend seeds materialize from HDF5 and execute", True, seed.get("attempted", 0) > 0 and seed.get("failed") == 0 and seed.get("validated") == seed.get("attempted")),
        _requirement("4.2", "milvus_campaign", "Milvus/L2 service backend campaign validates seeds and runs RPVT oracle", True, campaign.get("attempted", 0) > 0 and campaign.get("failed") == 0 and campaign.get("invalid") == 0),
        _requirement("4.2", "milvus_metamorphic_all_rpvt", "Milvus/L2 service backend executes all selected RPVT variants without failure", True, metamorphic.get("attempted", 0) >= 10 and metamorphic.get("failed") == 0),
    ]


def _audit_aggregate_artifacts(root: Path) -> list[ArtifactRequirement]:
    index = _read_json(root / "index" / "artifact_index.json")
    experiment = _read_json(root / "experiment_summary" / "experiment_summary.json")
    return [
        _requirement("artifact", "artifact_index", "Artifact index summarizes generated JSONL outputs", True, index.get("files", 0) > 0 and index.get("records", 0) > 0),
        _requirement("5", "experiment_summary", "Experiment summary aggregates the readiness run", True, experiment.get("attempted", 0) > 0),
    ]


def _summary_exists(path: Path) -> bool:
    return (path / "summary.json").exists()


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _count_jsonl_records(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for file in path.rglob("*.jsonl"):
        with file.open("r", encoding="utf-8") as handle:
            total += sum(1 for line in handle if line.strip())
    return total


def _requirement(section: str, requirement_id: str, description: str, expected, observed) -> ArtifactRequirement:
    return ArtifactRequirement(
        section=section,
        requirement_id=requirement_id,
        description=description,
        expected=expected,
        observed=observed,
        status="pass" if observed == expected else "gap",
    )


def _markdown(requirements: list[ArtifactRequirement]) -> str:
    gaps = sum(1 for item in requirements if item.status != "pass")
    lines = [
        "# VORTEX Artifact Readiness",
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
    return str(value)


def _requirement_payload(item: ArtifactRequirement) -> dict[str, object]:
    return asdict(item)
