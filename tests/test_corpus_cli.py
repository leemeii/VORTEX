import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from vortex.corpus import write_seed_corpus


def test_write_seed_corpus_creates_target_metric_layout():
    output = _clean_output_dir("writer")
    summary = write_seed_corpus(output, limit_per_metric=2, part_size=1)

    assert summary.total_records == 40
    assert (output / "qdrant" / "l2" / "part-00000.jsonl").exists()
    assert (output / "faiss" / "jaccard" / "part-00001.jsonl").exists()

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_distributed_seed_count"] == 474000
    assert manifest["generated_total_records"] == 40
    assert manifest["configs_per_query"] == 1
    assert manifest["seed_format"] == "jsonl"


def test_cli_generates_tiny_corpus():
    output = _clean_output_dir("cli")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vortex.cli",
            "seeds",
            "generate",
            "--output",
            str(output),
            "--limit-per-metric",
            "1",
            "--part-size",
            "10",
        ],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )

    assert "generated_total_records=20" in result.stdout
    assert "total_distributed_seed_count=474000" in result.stdout
    assert (output / "weaviate" / "hamming" / "part-00000.jsonl").exists()


def test_cli_generates_multiple_configs_per_query():
    output = _clean_output_dir("cli-multi-config")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vortex.cli",
            "seeds",
            "generate",
            "--output",
            str(output),
            "--limit-per-metric",
            "9",
            "--configs-per-query",
            "9",
            "--part-size",
            "20",
        ],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )

    assert "generated_total_records=180" in result.stdout
    records = [
        json.loads(line)
        for line in (output / "milvus" / "ip" / "part-00000.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {record["query_index"] for record in records} == {0}
    assert [record["config_index"] for record in records] == list(range(9))


def test_cli_prints_dataset_download_plan():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd() / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vortex.cli",
            "datasets",
            "download",
            "--dry-run",
        ],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )

    assert "glove-25-angular.hdf5" in result.stdout
    assert "lastfm-64-dot.hdf5" in result.stdout


def _clean_output_dir(name: str) -> Path:
    output = Path("test_outputs") / f"{name}-{uuid.uuid4().hex}"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    return output
