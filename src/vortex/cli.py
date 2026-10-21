from __future__ import annotations

import argparse
from pathlib import Path

from vortex.api_validation import write_api_validation_report
from vortex.artifact_index import write_artifact_index
from vortex.artifact_readiness import write_artifact_readiness
from vortex.bug_report import write_bug_reports
from vortex.campaign_matrix import write_campaign_matrix
from vortex.corpus import write_seed_corpus
from vortex.campaign import run_campaign
from vortex.coverage import summarize_artifact_coverage, summarize_seed_coverage, write_coverage_report
from vortex.downloader import build_download_plan, download_datasets
from vortex.execution_plan import write_execution_plan
from vortex.experiment import write_experiment_summary
from vortex.failure_taxonomy import classify_failure_file
from vortex.framework_audit import write_framework_audit
from vortex.faiss_adapter import FaissAdapter
from vortex.inconsistency import validate_inconsistencies
from vortex.milvus_adapter import MilvusAdapter, MilvusConnectionConfig
from vortex.materialize import materialize_seed
from vortex.metamorphic import run_metamorphic_cases
from vortex.qdrant_adapter import QdrantAdapter, QdrantConnectionConfig
from vortex.reduction import reduce_mismatch_cases
from vortex.reporting import write_summary_tables
from vortex.rpvt import rpvt_registry, rpvt_variants
from vortex.rpvt.artifacts import write_rpvt_artifacts
from vortex.rpvt.instance_runner import write_instance_runbook
from vortex.validate import validate_seed_file
from vortex.weaviate_adapter import WeaviateAdapter, WeaviateConnectionConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vortex")
    subparsers = parser.add_subparsers(dest="resource", required=True)

    coverage_parser = subparsers.add_parser("coverage")
    coverage_subparsers = coverage_parser.add_subparsers(dest="action", required=True)
    coverage_summarize_parser = coverage_subparsers.add_parser("summarize")
    coverage_summarize_parser.add_argument("--artifact-dir", type=Path, default=None)
    coverage_summarize_parser.add_argument("--seed-file", type=Path, default=None)
    coverage_summarize_parser.add_argument("--output-dir", type=Path, required=True)
    coverage_summarize_parser.add_argument("--rpvt-constructions", default="")
    coverage_index_parser = coverage_subparsers.add_parser("index-artifacts")
    coverage_index_parser.add_argument("--artifact-root", type=Path, required=True)
    coverage_index_parser.add_argument("--output-dir", type=Path, required=True)

    bugs_parser = subparsers.add_parser("bugs")
    bugs_subparsers = bugs_parser.add_subparsers(dest="action", required=True)
    bugs_report_parser = bugs_subparsers.add_parser("report")
    bugs_report_parser.add_argument("--manual-review-file", type=Path, required=True)
    bugs_report_parser.add_argument("--output-dir", type=Path, required=True)
    bugs_report_parser.add_argument("--limit", type=int, default=None)
    bugs_classify_parser = bugs_subparsers.add_parser("classify")
    bugs_classify_parser.add_argument("--input-file", type=Path, required=True)
    bugs_classify_parser.add_argument("--output-dir", type=Path, required=True)

    experiment_parser = subparsers.add_parser("experiment")
    experiment_subparsers = experiment_parser.add_subparsers(dest="action", required=True)
    experiment_summary_parser = experiment_subparsers.add_parser("summarize")
    experiment_summary_parser.add_argument("--artifact-root", type=Path, required=True)
    experiment_summary_parser.add_argument("--output-dir", type=Path, required=True)

    audit_parser = subparsers.add_parser("audit")
    audit_subparsers = audit_parser.add_subparsers(dest="action", required=True)
    framework_audit_parser = audit_subparsers.add_parser("framework")
    framework_audit_parser.add_argument("--output-dir", type=Path, required=True)
    framework_audit_parser.add_argument("--src-root", type=Path, default=Path("src/vortex"))
    summary_tables_parser = audit_subparsers.add_parser("tables")
    summary_tables_parser.add_argument("--output-dir", type=Path, required=True)
    artifact_audit_parser = audit_subparsers.add_parser("artifact")
    artifact_audit_parser.add_argument("--output-dir", type=Path, required=True)
    artifact_audit_parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/artifact_readiness"))

    rpvt_parser = subparsers.add_parser("rpvt")
    rpvt_subparsers = rpvt_parser.add_subparsers(dest="action", required=True)
    rpvt_artifacts_parser = rpvt_subparsers.add_parser("artifacts")
    rpvt_artifacts_parser.add_argument("--output-dir", type=Path, required=True)
    rpvt_artifacts_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], default=None)
    rpvt_artifacts_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], default=None)
    rpvt_artifacts_parser.add_argument("--limit-per-spec", type=int, default=8)
    rpvt_runbook_parser = rpvt_subparsers.add_parser("runbook")
    rpvt_runbook_parser.add_argument("--output-dir", type=Path, required=True)
    rpvt_runbook_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    rpvt_runbook_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    rpvt_runbook_parser.add_argument("--limit-per-spec", type=int, default=8)

    plan_parser = subparsers.add_parser("plan")
    plan_subparsers = plan_parser.add_subparsers(dest="action", required=True)
    plan_campaign_parser = plan_subparsers.add_parser("campaign")
    plan_campaign_parser.add_argument("--output-dir", type=Path, required=True)
    plan_campaign_parser.add_argument("--targets", default="")
    plan_campaign_parser.add_argument("--metrics", default="")
    plan_campaign_parser.add_argument("--seed-limit-per-metric", type=int, default=1000)
    plan_campaign_parser.add_argument("--shard-size", type=int, default=100)
    plan_campaign_parser.add_argument("--rpvt-limit", type=int, default=8)
    plan_matrix_parser = plan_subparsers.add_parser("matrix")
    plan_matrix_parser.add_argument("--output-dir", type=Path, required=True)
    plan_matrix_parser.add_argument("--targets", default="")
    plan_matrix_parser.add_argument("--metrics", default="")
    plan_matrix_parser.add_argument("--max-api-profiles", type=int, default=16)
    plan_matrix_parser.add_argument("--max-rpvt", type=int, default=8)
    plan_matrix_parser.add_argument("--seed-slice", default="part-00000")

    datasets_parser = subparsers.add_parser("datasets")
    datasets_subparsers = datasets_parser.add_subparsers(dest="action", required=True)
    download_parser = datasets_subparsers.add_parser("download")
    download_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    download_parser.add_argument("--dry-run", action="store_true")
    download_parser.add_argument("--overwrite", action="store_true")

    seeds_parser = subparsers.add_parser("seeds")
    seeds_subparsers = seeds_parser.add_subparsers(dest="action", required=True)
    generate_parser = seeds_subparsers.add_parser("generate")
    generate_parser.add_argument("--output", type=Path, default=Path("corpus/seeds"))
    generate_parser.add_argument("--limit-per-metric", type=int, default=None)
    generate_parser.add_argument("--part-size", type=int, default=10_000)
    generate_parser.add_argument("--configs-per-query", type=int, default=1)
    validate_parser = seeds_subparsers.add_parser("validate")
    validate_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    validate_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    validate_parser.add_argument("--seed-file", type=Path, default=None)
    validate_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    validate_parser.add_argument("--output-dir", type=Path, default=None)
    validate_parser.add_argument("--limit", type=int, required=True)
    validate_parser.add_argument("--candidate-count", type=int, default=1000)
    validate_parser.add_argument("--qdrant-url", default="http://localhost:6333")
    validate_parser.add_argument("--weaviate-url", default="http://localhost:8080")
    validate_parser.add_argument("--milvus-host", default="localhost")
    validate_parser.add_argument("--milvus-port", type=int, default=19530)
    api_validate_parser = seeds_subparsers.add_parser("api-validate")
    api_validate_parser.add_argument("--seed-file", type=Path, required=True)
    api_validate_parser.add_argument("--output-dir", type=Path, required=True)
    api_validate_parser.add_argument("--limit", type=int, default=None)
    metamorphic_parser = seeds_subparsers.add_parser("metamorphic")
    metamorphic_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    metamorphic_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    metamorphic_parser.add_argument("--seed-file", type=Path, default=None)
    metamorphic_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    metamorphic_parser.add_argument("--output-dir", type=Path, default=None)
    metamorphic_parser.add_argument("--limit", type=int, required=True)
    metamorphic_parser.add_argument("--candidate-count", type=int, default=1000)
    metamorphic_parser.add_argument("--qdrant-url", default="http://localhost:6333")
    metamorphic_parser.add_argument("--weaviate-url", default="http://localhost:8080")
    metamorphic_parser.add_argument("--milvus-host", default="localhost")
    metamorphic_parser.add_argument("--milvus-port", type=int, default=19530)
    metamorphic_parser.add_argument("--rpvt-constructions", default="default")
    campaign_parser = seeds_subparsers.add_parser("campaign")
    campaign_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    campaign_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    campaign_parser.add_argument("--seed-file", type=Path, default=None)
    campaign_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    campaign_parser.add_argument("--output-dir", type=Path, default=None)
    campaign_parser.add_argument("--limit", type=int, required=True)
    campaign_parser.add_argument("--candidate-count", type=int, default=1000)
    campaign_parser.add_argument("--qdrant-url", default="http://localhost:6333")
    campaign_parser.add_argument("--weaviate-url", default="http://localhost:8080")
    campaign_parser.add_argument("--milvus-host", default="localhost")
    campaign_parser.add_argument("--milvus-port", type=int, default=19530)
    campaign_parser.add_argument("--rpvt-constructions", default="default")
    inconsistency_parser = seeds_subparsers.add_parser("inconsistency-validate")
    inconsistency_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    inconsistency_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    inconsistency_parser.add_argument("--seed-file", type=Path, default=None)
    inconsistency_parser.add_argument("--mismatch-file", type=Path, default=None)
    inconsistency_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    inconsistency_parser.add_argument("--output-dir", type=Path, default=None)
    inconsistency_parser.add_argument("--limit", type=int, required=True)
    inconsistency_parser.add_argument("--candidate-count", type=int, default=1000)
    inconsistency_parser.add_argument("--qdrant-url", default="http://localhost:6333")
    inconsistency_parser.add_argument("--weaviate-url", default="http://localhost:8080")
    inconsistency_parser.add_argument("--milvus-host", default="localhost")
    inconsistency_parser.add_argument("--milvus-port", type=int, default=19530)
    reduce_parser = seeds_subparsers.add_parser("reduce-mismatch")
    reduce_parser.add_argument("--target", choices=["qdrant", "weaviate", "milvus", "faiss"], required=True)
    reduce_parser.add_argument("--metric", choices=["l1", "l2", "cosine", "ip", "hamming", "jaccard"], required=True)
    reduce_parser.add_argument("--seed-file", type=Path, default=None)
    reduce_parser.add_argument("--mismatch-file", type=Path, default=None)
    reduce_parser.add_argument("--raw-dir", type=Path, default=Path("data/ann_benchmarks/raw"))
    reduce_parser.add_argument("--output-dir", type=Path, default=None)
    reduce_parser.add_argument("--limit", type=int, required=True)
    reduce_parser.add_argument("--candidate-count", type=int, default=1000)
    reduce_parser.add_argument("--rpvt-construction", default=None)
    reduce_parser.add_argument("--qdrant-url", default="http://localhost:6333")
    reduce_parser.add_argument("--weaviate-url", default="http://localhost:8080")
    reduce_parser.add_argument("--milvus-host", default="localhost")
    reduce_parser.add_argument("--milvus-port", type=int, default=19530)

    args = parser.parse_args(argv)
    if args.resource == "coverage" and args.action == "summarize":
        constructions = tuple(item.strip() for item in args.rpvt_constructions.split(",") if item.strip())
        if args.artifact_dir is not None:
            summary = summarize_artifact_coverage(args.artifact_dir)
        elif args.seed_file is not None:
            from vortex.seeds import SeedRecord
            import json

            with args.seed_file.open("r", encoding="utf-8") as handle:
                summary = summarize_seed_coverage((SeedRecord(**json.loads(line)) for line in handle if line.strip()), constructions)
        else:
            parser.error("coverage summarize requires --artifact-dir or --seed-file")
        write_coverage_report(summary, args.output_dir)
        print(f"seeds={summary.seeds} output_dir={args.output_dir}")
        return 0
    if args.resource == "coverage" and args.action == "index-artifacts":
        index = write_artifact_index(args.artifact_root, args.output_dir)
        print(f"files={index.files} records={index.records} output_dir={args.output_dir}")
        return 0
    if args.resource == "bugs" and args.action == "report":
        reports = write_bug_reports(args.manual_review_file, args.output_dir, limit=args.limit)
        print(f"reports={len(reports)} output_dir={args.output_dir}")
        return 0
    if args.resource == "bugs" and args.action == "classify":
        summary = classify_failure_file(args.input_file, args.output_dir)
        print(f"total={summary.total} categories={len(summary.by_category)} output_dir={args.output_dir}")
        return 0
    if args.resource == "experiment" and args.action == "summarize":
        stats = write_experiment_summary(args.artifact_root, args.output_dir)
        print(f"attempted={stats.attempted} mismatches={stats.mismatches} output_dir={args.output_dir}")
        return 0
    if args.resource == "audit" and args.action == "framework":
        requirements = write_framework_audit(args.output_dir, src_root=args.src_root)
        gaps = sum(1 for requirement in requirements if requirement.status == "gap")
        print(f"requirements={len(requirements)} gaps={gaps} output_dir={args.output_dir}")
        return 0
    if args.resource == "audit" and args.action == "tables":
        tables = write_summary_tables(args.output_dir)
        print(f"tables={len(tables)} output_dir={args.output_dir}")
        return 0
    if args.resource == "audit" and args.action == "artifact":
        requirements = write_artifact_readiness(args.output_dir, artifact_root=args.artifact_root)
        gaps = sum(1 for requirement in requirements if requirement.status == "gap")
        print(f"requirements={len(requirements)} gaps={gaps} output_dir={args.output_dir}")
        return 0
    if args.resource == "rpvt" and args.action == "artifacts":
        if (args.target is None) != (args.metric is None):
            parser.error("rpvt artifacts requires both --target and --metric, or neither")
        bundle = write_rpvt_artifacts(
            args.output_dir,
            target=args.target,
            metric=args.metric,
            limit_per_spec=args.limit_per_spec,
        )
        if "summary" in bundle:
            print(f"target_metric_pairs={bundle['summary']['target_metric_pairs']} output_dir={args.output_dir}")
        else:
            total = bundle["parameter_grid"]["summary"]["total"]
            print(f"target={bundle['target']} metric={bundle['metric']} parameter_points={total} output_dir={args.output_dir}")
        return 0
    if args.resource == "rpvt" and args.action == "runbook":
        runbook = write_instance_runbook(args.output_dir, args.target, args.metric, limit_per_spec=args.limit_per_spec)
        print(
            f"target={runbook.target} "
            f"metric={runbook.metric} "
            f"instances={runbook.total_instances} "
            f"parameter_points={runbook.total_parameter_points} "
            f"output_dir={args.output_dir}"
        )
        return 0
    if args.resource == "plan" and args.action == "campaign":
        targets = _split_csv(args.targets)
        metrics = _split_csv(args.metrics)
        plan = write_execution_plan(
            args.output_dir,
            targets=targets or None,
            metrics=metrics or None,
            seed_limit_per_metric=args.seed_limit_per_metric,
            shard_size=args.shard_size,
            rpvt_limit=args.rpvt_limit,
        )
        print(f"shards={plan.total_shards} seeds={plan.total_seeds} output_dir={args.output_dir}")
        return 0
    if args.resource == "plan" and args.action == "matrix":
        matrix = write_campaign_matrix(
            args.output_dir,
            targets=_split_csv(args.targets) or None,
            metrics=_split_csv(args.metrics) or None,
            max_api_profiles=args.max_api_profiles,
            max_rpvt=args.max_rpvt,
            seed_slice=args.seed_slice,
        )
        print(f"cells={matrix.total_cells} output_dir={args.output_dir}")
        return 0
    if args.resource == "datasets" and args.action == "download":
        if args.dry_run:
            for item in build_download_plan(args.raw_dir):
                print(f"{item.dataset} {item.url} -> {item.destination}")
            return 0
        results = download_datasets(args.raw_dir, overwrite=args.overwrite)
        for result in results:
            print(f"{result.status} {result.dataset} {result.destination} {result.bytes_written}")
        return 0
    if args.resource == "seeds" and args.action == "generate":
        summary = write_seed_corpus(
            args.output,
            limit_per_metric=args.limit_per_metric,
            part_size=args.part_size,
            configs_per_query=args.configs_per_query,
        )
        print(
            "generated_total_records="
            f"{summary.generated_total_records} "
            "total_distributed_seed_count="
            f"{summary.total_distributed_seed_count}"
        )
        return 0
    if args.resource == "seeds" and args.action == "validate":
        seed_file = args.seed_file or Path("corpus/seeds") / args.target / args.metric / "part-00000.jsonl"
        output_dir = args.output_dir or Path("artifacts/seed_validation") / args.target / args.metric
        adapter = _build_adapter(args)
        summary = validate_seed_file(
            seed_file=seed_file,
            raw_dir=args.raw_dir,
            output_dir=output_dir,
            adapter=adapter,
            limit=args.limit,
            candidate_count=args.candidate_count,
        )
        print(
            f"attempted={summary.attempted} "
            f"validated={summary.validated} "
            f"failed={summary.failed} "
            f"output_dir={summary.output_dir}"
        )
        return 0
    if args.resource == "seeds" and args.action == "api-validate":
        summary = write_api_validation_report(_seed_record_iter(args.seed_file, limit=args.limit), args.output_dir)
        print(
            f"total={summary.total} "
            f"valid={summary.valid} "
            f"invalid={summary.invalid} "
            f"output_dir={args.output_dir}"
        )
        return 0
    if args.resource == "seeds" and args.action == "metamorphic":
        seed_file = args.seed_file or Path("corpus/seeds") / args.target / args.metric / "part-00000.jsonl"
        output_dir = args.output_dir or Path("artifacts/metamorphic") / args.target / args.metric
        adapter = _build_adapter(args)
        constructions = _rpvt_constructions(args.target, args.metric, args.rpvt_constructions)
        seeds = _materialized_seed_iter(seed_file, args.raw_dir, args.limit, args.candidate_count)
        summary = run_metamorphic_cases(seeds, output_dir, adapter, constructions=constructions)
        print(
            f"attempted={summary.attempted} "
            f"passed={summary.passed} "
            f"mismatches={summary.mismatches} "
            f"failed={summary.failed} "
            f"output_dir={output_dir}"
        )
        return 0
    if args.resource == "seeds" and args.action == "campaign":
        seed_file = args.seed_file or Path("corpus/seeds") / args.target / args.metric / "part-00000.jsonl"
        output_dir = args.output_dir or Path("artifacts/campaign") / args.target / args.metric
        adapter = _build_adapter(args)
        constructions = _rpvt_constructions(args.target, args.metric, args.rpvt_constructions)
        seeds = _materialized_seed_iter(seed_file, args.raw_dir, args.limit, args.candidate_count)
        summary = run_campaign(seeds, output_dir, adapter, constructions=constructions)
        print(
            f"attempted={summary.attempted} "
            f"valid={summary.valid} "
            f"invalid={summary.invalid} "
            f"passed={summary.passed} "
            f"mismatches={summary.mismatches} "
            f"failed={summary.failed} "
            f"output_dir={output_dir}"
        )
        return 0
    if args.resource == "seeds" and args.action == "inconsistency-validate":
        seed_file = args.seed_file or Path("corpus/seeds") / args.target / args.metric / "part-00000.jsonl"
        mismatch_file = args.mismatch_file or Path("artifacts/campaign") / args.target / args.metric / "mismatches.jsonl"
        output_dir = args.output_dir or Path("artifacts/inconsistency_validation") / args.target / args.metric
        adapter = _build_adapter(args)
        seed_ids = _seed_ids_from_mismatches(mismatch_file) if mismatch_file.exists() else None
        seeds = _materialized_seed_iter(seed_file, args.raw_dir, args.limit, args.candidate_count, seed_ids=seed_ids)
        summary = validate_inconsistencies(seeds, output_dir, adapter)
        print(
            f"attempted={summary.attempted} "
            f"localized_approximation={summary.localized_approximation} "
            f"resolved_by_exact={summary.resolved_by_exact} "
            f"manual_contract_review={summary.manual_contract_review} "
            f"failed={summary.failed} "
            f"output_dir={output_dir}"
        )
        return 0
    if args.resource == "seeds" and args.action == "reduce-mismatch":
        seed_file = args.seed_file or Path("corpus/seeds") / args.target / args.metric / "part-00000.jsonl"
        mismatch_file = args.mismatch_file or Path("artifacts/campaign") / args.target / args.metric / "mismatches.jsonl"
        output_dir = args.output_dir or Path("artifacts/reduction") / args.target / args.metric
        adapter = _build_adapter(args)
        seed_ids = _seed_ids_from_mismatches(mismatch_file) if mismatch_file.exists() else None
        seeds = list(_materialized_seed_iter(seed_file, args.raw_dir, args.limit, args.candidate_count, seed_ids=seed_ids))
        results = reduce_mismatch_cases(seeds, output_dir, adapter, construction=args.rpvt_construction)
        print(
            f"attempted={len(results)} "
            f"preserved_mismatch={sum(1 for result in results if result.preserved_mismatch)} "
            f"output_dir={output_dir}"
        )
        return 0
    parser.error("unsupported command")
    return 2


def _build_adapter(args):
    if args.target == "qdrant":
        return QdrantAdapter(QdrantConnectionConfig(url=args.qdrant_url))
    if args.target == "weaviate":
        return WeaviateAdapter(WeaviateConnectionConfig(url=args.weaviate_url))
    if args.target == "milvus":
        return MilvusAdapter(MilvusConnectionConfig(host=args.milvus_host, port=args.milvus_port))
    if args.target == "faiss":
        return FaissAdapter()
    raise ValueError(f"unsupported target: {args.target}")


def _rpvt_constructions(target: str, metric: str, value: str) -> tuple[str, ...] | None:
    normalized = value.strip().lower()
    if normalized == "default":
        return None
    if normalized == "all":
        return rpvt_variants(metric)
    requested = tuple(item.strip() for item in value.split(",") if item.strip())
    allowed = set(rpvt_variants(metric))
    unknown = [item for item in requested if item not in allowed]
    if unknown:
        raise ValueError(f"unsupported RPVT construction(s) for {target}/{metric}: {', '.join(unknown)}")
    default = rpvt_registry()[(target, metric)].construction
    return requested or (default,)


def _materialized_seed_iter(
    seed_file: Path,
    raw_dir: Path,
    limit: int,
    candidate_count: int,
    seed_ids: set[str] | None = None,
):
    import json

    from vortex.seeds import SeedRecord

    emitted = 0
    with seed_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            if seed_ids is not None and payload["seed_id"] not in seed_ids:
                continue
            if emitted >= limit:
                break
            emitted += 1
            yield materialize_seed(SeedRecord(**payload), raw_dir, candidate_count=candidate_count)


def _seed_record_iter(seed_file: Path, limit: int | None = None):
    import json

    from vortex.seeds import SeedRecord

    emitted = 0
    with seed_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if limit is not None and emitted >= limit:
                break
            emitted += 1
            yield SeedRecord(**json.loads(line))


def _seed_ids_from_mismatches(mismatch_file: Path) -> set[str]:
    import json

    seed_ids = set()
    with mismatch_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                seed_ids.add(str(json.loads(line)["seed_id"]))
    return seed_ids


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


if __name__ == "__main__":
    raise SystemExit(main())
