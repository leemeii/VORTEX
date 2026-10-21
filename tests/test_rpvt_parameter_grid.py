from vortex.rpvt.parameter_grid import framework_scale_parameter_grid, parameter_grid_for, summarize_parameter_grid
from vortex.rpvt.stress_suites import all_stress_suites, stress_suites_for


def test_parameter_grid_expands_instance_domains():
    points = parameter_grid_for("qdrant", "l2", limit_per_spec=3)

    assert points
    assert any(point.construction == "affine_scale_translate" for point in points)
    assert any("dimension_change" in point.tags for point in points)


def test_framework_scale_parameter_grid_summary_counts_metrics_and_tags():
    points = framework_scale_parameter_grid(limit_per_spec=2)
    summary = summarize_parameter_grid(points)

    assert summary["total"] > 100
    assert "l2" in summary["by_metric"]
    assert "matrix_kernel" in summary["by_tag"]


def test_stress_suites_group_instances_by_purpose():
    suites = stress_suites_for("qdrant", "l2")

    assert any(suite.purpose == "dimension_change" for suite in suites)
    assert any(suite.parameter_points for suite in suites)
    assert len(all_stress_suites()) >= 20
