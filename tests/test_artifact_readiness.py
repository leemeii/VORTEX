import json
import tomllib
from pathlib import Path

from vortex.artifact_readiness import audit_artifact_readiness, write_artifact_readiness
from vortex.cli import main
from vortex.targets import get_target


def test_artifact_readiness_requires_full_scale_inputs_and_docs():
    requirements = audit_artifact_readiness()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["readme_release_language"].status == "pass"
    assert by_id["service_backend_runbooks"].status == "pass"
    assert Path("docker/weaviate/docker-compose.yml").exists()
    assert by_id["full_scale_seed_manifest"].observed == 474000
    assert by_id["full_scale_seed_records"].observed == 474000
    assert by_id["ann_hdf5_dataset_files"].observed == 10


def test_artifact_readiness_requires_real_faiss_end_to_end_evidence():
    requirements = audit_artifact_readiness()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["faiss_api_validation"].status == "pass"
    assert by_id["faiss_seed_validation"].status == "pass"
    assert by_id["faiss_campaign"].status == "pass"
    assert by_id["faiss_metamorphic_all_rpvt"].status == "pass"
    assert by_id["faiss_inconsistency_validation"].status == "pass"
    assert by_id["faiss_reduction"].status == "pass"
    assert by_id["faiss_bug_report_generation"].status == "pass"
    assert by_id["artifact_index"].status == "pass"
    assert by_id["experiment_summary"].status == "pass"


def test_artifact_readiness_records_qdrant_service_backend_evidence():
    requirements = audit_artifact_readiness()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["qdrant_seed_validation"].status == "pass"
    assert by_id["qdrant_campaign"].status == "pass"
    assert by_id["qdrant_metamorphic_all_rpvt"].status == "pass"


def test_artifact_readiness_records_weaviate_service_backend_evidence():
    requirements = audit_artifact_readiness()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["weaviate_seed_validation"].status == "pass"
    assert by_id["weaviate_campaign"].status == "pass"
    assert by_id["weaviate_metamorphic_all_rpvt"].status == "pass"


def test_artifact_readiness_records_milvus_service_backend_evidence():
    requirements = audit_artifact_readiness()
    by_id = {item.requirement_id: item for item in requirements}

    assert by_id["milvus_seed_validation"].status == "pass"
    assert by_id["milvus_campaign"].status == "pass"
    assert by_id["milvus_metamorphic_all_rpvt"].status == "pass"


def test_write_artifact_readiness_outputs_json_and_markdown():
    output = Path("test_outputs/artifact_readiness/basic")

    requirements = write_artifact_readiness(output)
    markdown = (output / "artifact_readiness.md").read_text(encoding="utf-8")

    assert requirements
    assert json.loads((output / "artifact_readiness.json").read_text(encoding="utf-8"))
    assert "VORTEX Artifact Readiness" in markdown
    assert f"requirements={len(requirements)} gaps=0" in markdown


def test_cli_audit_artifact_writes_readiness_report(capsys):
    output = Path("test_outputs/artifact_readiness/cli")

    code = main(["audit", "artifact", "--output-dir", str(output)])

    captured = capsys.readouterr()
    assert code == 0
    assert "requirements=" in captured.out
    assert "gaps=0" in captured.out
    assert (output / "artifact_readiness.json").exists()


def test_pyproject_declares_full_runtime_dependencies():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    optional = pyproject["project"]["optional-dependencies"]
    full = set(optional["full"])

    assert "numpy" in full
    assert "h5py" in full
    assert "faiss-cpu" in full
    assert "pytest" in full
    assert "qdrant-client" in full
    assert "pymilvus" in full


def test_docker_compose_versions_match_target_specs():
    qdrant = Path("docker/qdrant/docker-compose.yml").read_text(encoding="utf-8")
    weaviate = Path("docker/weaviate/docker-compose.yml").read_text(encoding="utf-8")
    milvus = Path("docker/milvus/docker-compose.yml").read_text(encoding="utf-8")

    assert f"qdrant/qdrant:v{get_target('qdrant').version}" in qdrant
    assert f"semitechnologies/weaviate:{get_target('weaviate').version}" in weaviate
    assert f"milvusdb/milvus:v{get_target('milvus').version}" in milvus


def test_release_package_script_includes_core_paths():
    script = Path("scripts/build_release_package.ps1").read_text(encoding="utf-8")

    assert "src" in script
    assert "tests" in script
    assert '"scripts"' in script
    assert "tar.exe" in script
    assert "Compress-Archive" not in script
