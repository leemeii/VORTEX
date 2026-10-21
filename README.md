# VORTEX

VORTEX is a full-scale framework for testing vector DBMS ranking behavior with
ranking-preserving vector transformations. It provides seed-corpus generation,
dataset materialization, backend adapters, RPVT construction, metamorphic
oracles, campaign execution, inconsistency validation, reduction, bug-report
generation, coverage indexing, and experiment summaries.

The framework targets Qdrant, Weaviate, Milvus, and Faiss across dense,
binary, and set-style metrics. It keeps generated inputs and runtime evidence
as data outside the source tree, while the repository contains the reusable
framework code, tests, Docker service definitions, and CLI entry points needed
to reproduce runs.

## Capabilities

- Deterministic JSONL seed generation for 474,000 target/metric records.
- ANN-Benchmarks dataset loading for dense, binary, and sparse set inputs.
- Target-aware API profiles for index, query, filter, search-parameter, return
  payload, and quantization settings.
- RPVT instances for L1, L2, cosine, inner product, hamming, and jaccard
  ranking behavior.
- Backend adapters for Qdrant, Weaviate, Milvus, and Faiss.
- Metamorphic oracle execution for original and transformed cases.
- Campaign validation that combines seed acceptance checks with RPVT execution.
- Inconsistency validation, reduction, failure classification, and bug-report
  generation.
- Coverage indexing, summary-table generation, and framework readiness audits.

## Repository Layout

```text
src/vortex/              Framework implementation
src/vortex/rpvt/         RPVT constructions, policies, and parameter grids
tests/                   Unit and integration coverage for the framework
docker/qdrant/           Local Qdrant service definition
docker/weaviate/         Local Weaviate service definition
docker/milvus/           Local Milvus service definition
scripts/                 Release and utility scripts
```

Generated data is intentionally not part of the core source package:

```text
corpus/seeds/            Generated seed corpus
data/ann_benchmarks/raw/ Downloaded HDF5 datasets
artifacts/               Runtime outputs, reports, reductions, summaries
test_outputs/            Test-generated temporary outputs
```

## Installation

Use Python 3.11 or newer.

```powershell
python -m pip install -e ".[full]"
```

For framework-only development without service clients, install the package in
editable mode and add the dependencies needed by the tests you plan to run.

```powershell
python -m pip install -e .
```

## Seed Corpus

The configured full corpus contains 474,000 generated seed records. Each record
references a target, metric, dataset, query index, candidate sampling recipe,
and backend execution configuration. Vectors are materialized from HDF5 files at
runtime, so seed files stay compact and deterministic.

Target/metric distribution:

```text
qdrant    122,000
weaviate  124,000
milvus    103,500
faiss     124,500
total     474,000
```

Generate a bounded development corpus:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds generate --output corpus/seeds --limit-per-metric 2 --part-size 1000
```

Generate the full configured corpus:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds generate --output corpus/seeds --part-size 10000
```

Generate a wider configuration corpus:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds generate --output corpus/seeds-wide --configs-per-query 9 --part-size 10000
```

The generator writes target/metric JSONL partitions and a manifest with
`generated_total_records`, `total_distributed_seed_count`,
`target_distribution`, and generation parameters.

## Datasets

The framework expects ANN-Benchmarks HDF5 files under:

```text
data/ann_benchmarks/raw/
```

Inspect the configured download plan:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli datasets download --dry-run
```

Download or refresh datasets:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli datasets download --raw-dir data/ann_benchmarks/raw
```

## Local Services

Start Qdrant:

```powershell
docker compose -f docker/qdrant/docker-compose.yml up -d
```

Start Weaviate:

```powershell
docker compose -f docker/weaviate/docker-compose.yml up -d
```

Start Milvus:

```powershell
$env:VORTEX_MILVUS_MINIO_USER = "<local-minio-user>"
$env:VORTEX_MILVUS_MINIO_PASS = "<local-minio-pass>"
docker compose -f docker/milvus/docker-compose.yml -p vortex-milvus up -d
```

## Validation

Validate generated seed API configurations:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds api-validate --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --limit 20 --output-dir artifacts/api_validation/faiss_l2
```

Validate materialization and backend execution:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds validate --target faiss --metric l2 --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --limit 2 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/seed_validation/faiss_l2
```

Service-backed validation examples:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds validate --target qdrant --metric l2 --seed-file corpus/seeds/qdrant/l2/part-00000.jsonl --limit 1 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/seed_validation/qdrant_l2 --qdrant-url http://localhost:6333
python -m vortex.cli seeds validate --target weaviate --metric l2 --seed-file corpus/seeds/weaviate/l2/part-00000.jsonl --limit 1 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/seed_validation/weaviate_l2 --weaviate-url http://localhost:8080
python -m vortex.cli seeds validate --target milvus --metric l2 --seed-file corpus/seeds/milvus/l2/part-00000.jsonl --limit 1 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/seed_validation/milvus_l2 --milvus-host localhost --milvus-port 19530
```

## Campaigns And RPVT

Run a campaign with seed validation and metamorphic checking:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds campaign --target faiss --metric l2 --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --limit 2 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/campaign/faiss_l2
```

Run all configured RPVT variants for a target/metric pair:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds metamorphic --target faiss --metric l2 --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --limit 2 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/metamorphic/faiss_l2 --rpvt-constructions all
```

Generate RPVT runbooks and parameter bundles:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli rpvt runbook --target qdrant --metric l2 --output-dir artifacts/rpvt_runbook/qdrant_l2
python -m vortex.cli rpvt artifacts --target qdrant --metric l2 --output-dir artifacts/rpvt/qdrant_l2
```

## Inconsistency Workflow

Validate campaign mismatches with accuracy escalation:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds inconsistency-validate --target faiss --metric l2 --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --mismatch-file artifacts/campaign/faiss_l2/mismatches.jsonl --limit 2 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/inconsistency_validation/faiss_l2
```

Reduce mismatch cases:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli seeds reduce-mismatch --target faiss --metric l2 --seed-file corpus/seeds/faiss/l2/part-00000.jsonl --mismatch-file artifacts/campaign/faiss_l2/mismatches.jsonl --limit 2 --candidate-count 100 --raw-dir data/ann_benchmarks/raw --output-dir artifacts/reduction/faiss_l2
```

Generate structured issue reports from manual-review records:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli bugs report --manual-review-file artifacts/inconsistency_validation/faiss_l2/manual_contract_review.jsonl --output-dir artifacts/bug_reports/faiss_l2
```

## Planning And Summaries

Create execution plans:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli plan campaign --output-dir artifacts/plans/campaign --targets qdrant,weaviate,milvus,faiss --metrics l2 --seed-limit-per-metric 1000 --shard-size 100
python -m vortex.cli plan matrix --output-dir artifacts/plans/matrix --targets qdrant,weaviate,milvus,faiss --metrics l2 --max-api-profiles 16 --max-rpvt 8
```

Index generated JSONL outputs and summarize a run:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli coverage index-artifacts --artifact-root artifacts --output-dir artifacts/index
python -m vortex.cli experiment summarize --artifact-root artifacts --output-dir artifacts/experiment_summary
```

Write framework summary tables:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli audit tables --output-dir artifacts/summary_tables
```

Run the framework compliance audit:

```powershell
$env:PYTHONPATH = "src"
python -m vortex.cli audit framework --output-dir artifacts/framework_audit
```

## Verification

Run the test suite:

```powershell
python -m pytest -q
```
