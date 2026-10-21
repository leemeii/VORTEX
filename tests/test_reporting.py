import json
from pathlib import Path

from vortex.reporting import build_summary_tables, write_summary_tables


def test_build_summary_tables_contains_targets_rpvt_and_api_rows():
    tables = build_summary_tables()
    names = {table.name for table in tables}

    assert {"target_metric_matrix", "rpvt_construction_matrix", "api_mutation_matrix"} <= names
    assert any(row["target"] == "qdrant" for table in tables for row in table.rows if "target" in row)


def test_write_summary_tables_outputs_json_and_markdown():
    output = Path("test_outputs/reporting/basic")

    tables = write_summary_tables(output)

    assert tables
    assert json.loads((output / "summary_tables.json").read_text(encoding="utf-8"))
    markdown = (output / "summary_tables.md").read_text(encoding="utf-8")
    assert "target_metric_matrix" in markdown
    assert "rpvt_construction_matrix" in markdown
