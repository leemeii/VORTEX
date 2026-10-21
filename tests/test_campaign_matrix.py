from pathlib import Path

from vortex.campaign_matrix import build_campaign_matrix, write_campaign_matrix


def test_build_campaign_matrix_combines_targets_metrics_apis_and_rpvts():
    matrix = build_campaign_matrix(targets=("qdrant",), metrics=("l2",), max_api_profiles=3, max_rpvt=2)

    assert matrix.total_cells == 6
    assert matrix.cells[0].target == "qdrant"
    assert matrix.cells[0].metric == "l2"
    assert matrix.cells[0].api_profile_id
    assert matrix.cells[0].rpvt_construction


def test_write_campaign_matrix_outputs_jsonl_and_summary():
    output = Path("test_outputs/campaign_matrix/basic")

    matrix = write_campaign_matrix(output, targets=("faiss",), metrics=("hamming",), max_api_profiles=2, max_rpvt=2)

    assert matrix.total_cells == 4
    assert (output / "campaign_matrix.json").exists()
    assert (output / "campaign_cells.jsonl").exists()
