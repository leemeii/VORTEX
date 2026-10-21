from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from vortex.rpvt.construction_docs import construction_doc_for
from vortex.rpvt.parameter_grid import parameter_grid_for_spec
from vortex.rpvt.policy import ranked_policies
from vortex.rpvt.sampling import sample_summary


@dataclass(frozen=True)
class RPVTPlannedInstance:
    target: str
    metric: str
    construction: str
    family: str
    enabled: bool
    policy_priority: int
    parameter_points: tuple[dict[str, object], ...]
    validity_conditions: tuple[str, ...]
    preservation_argument: str
    escalation_modes: tuple[str, ...]
    artifact_fields: tuple[str, ...]


@dataclass(frozen=True)
class RPVTInstanceRunbook:
    target: str
    metric: str
    total_instances: int
    enabled_instances: int
    total_parameter_points: int
    sample_summary: dict[str, object]
    instances: tuple[RPVTPlannedInstance, ...]


def build_instance_runbook(target: str, metric: str, limit_per_spec: int | None = 8) -> RPVTInstanceRunbook:
    instances = []
    all_points = []
    for policy in ranked_policies(target, metric):
        doc = construction_doc_for(metric, policy.construction)
        spec = _spec_for_policy(policy)
        points = parameter_grid_for_spec(spec, limit=limit_per_spec)
        all_points.extend(points)
        instances.append(
            RPVTPlannedInstance(
                target=policy.target,
                metric=policy.metric,
                construction=policy.construction,
                family=policy.family,
                enabled=policy.enabled,
                policy_priority=policy.priority,
                parameter_points=tuple(asdict(point) for point in points),
                validity_conditions=doc.validity_conditions,
                preservation_argument=doc.preservation_argument,
                escalation_modes=policy.escalation_modes,
                artifact_fields=policy.artifact_fields,
            )
        )
    return RPVTInstanceRunbook(
        target=target,
        metric=metric,
        total_instances=len(instances),
        enabled_instances=sum(1 for instance in instances if instance.enabled),
        total_parameter_points=len(all_points),
        sample_summary=sample_summary(all_points),
        instances=tuple(instances),
    )


def write_instance_runbook(output_dir: Path, target: str, metric: str, limit_per_spec: int | None = 8) -> RPVTInstanceRunbook:
    output_dir.mkdir(parents=True, exist_ok=True)
    runbook = build_instance_runbook(target, metric, limit_per_spec=limit_per_spec)
    (output_dir / "rpvt_runbook.json").write_text(json.dumps(_runbook_payload(runbook), indent=2, sort_keys=True) + "\n")
    (output_dir / "rpvt_runbook.md").write_text(_markdown(runbook), encoding="utf-8")
    return runbook


def _spec_for_policy(policy):
    from vortex.rpvt.instances import spec_for

    return spec_for(policy.target, policy.metric, policy.construction)


def _runbook_payload(runbook: RPVTInstanceRunbook) -> dict[str, object]:
    payload = asdict(runbook)
    payload["instances"] = [asdict(instance) for instance in runbook.instances]
    return payload


def _markdown(runbook: RPVTInstanceRunbook) -> str:
    lines = [
        "# RPVT Instance Runbook",
        "",
        f"Target: `{runbook.target}`",
        f"Metric: `{runbook.metric}`",
        f"Instances: {runbook.total_instances}",
        f"Enabled: {runbook.enabled_instances}",
        f"Parameter points: {runbook.total_parameter_points}",
        "",
        "| Construction | Family | Enabled | Priority | Points | Escalation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for instance in runbook.instances:
        lines.append(
            "| "
            + " | ".join(
                [
                    instance.construction,
                    instance.family,
                    str(instance.enabled),
                    str(instance.policy_priority),
                    str(len(instance.parameter_points)),
                    ", ".join(instance.escalation_modes),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
