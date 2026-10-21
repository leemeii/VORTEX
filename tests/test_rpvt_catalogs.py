from vortex.rpvt.construction_docs import construction_doc_for, construction_docs, metric_construction_table
from vortex.rpvt.sampling import balanced_parameter_sample, stress_tag_sample


def test_construction_docs_cover_every_registered_variant():
    docs = construction_docs()

    assert docs
    assert all(doc.validity_conditions for doc in docs)
    assert all(doc.preservation_argument for doc in docs)
    assert construction_doc_for("l2", "l2_householder").matrix_form != ""


def test_metric_construction_table_groups_by_metric_and_family():
    table = metric_construction_table()

    assert "l2" in table
    assert "orthonormal" in table["l2"]
    assert "l2_householder" in table["l2"]["orthonormal"]


def test_balanced_parameter_sample_limits_per_family():
    sample = balanced_parameter_sample("qdrant", "l2", per_family=2)

    families = {}
    for point in sample:
        families.setdefault(point.tags[0], 0)
        families[point.tags[0]] += 1
    assert sample
    assert max(families.values()) <= 2


def test_stress_tag_sample_selects_requested_tag():
    sample = stress_tag_sample("weaviate", "cosine", "matrix_kernel", limit=3)

    assert sample
    assert all("matrix_kernel" in point.tags for point in sample)
