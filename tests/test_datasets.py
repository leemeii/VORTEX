from vortex.datasets import get_ann_datasets, metric_data_unit_counts


def test_ann_manifest_matches_configured_dataset_matrix():
    datasets = {dataset.name: dataset for dataset in get_ann_datasets()}

    assert set(datasets) == {
        "glove-25-angular",
        "glove-100-angular",
        "nytimes-256-angular",
        "sift-128-euclidean",
        "gist-960-euclidean",
        "fashion-mnist-784-euclidean",
        "sift-256-hamming",
        "word2bits-800-hamming",
        "kosarak-jaccard",
        "lastfm-64-dot",
    }
    assert datasets["glove-25-angular"].metric == "cosine"
    assert datasets["sift-128-euclidean"].dimensions == 128
    assert datasets["kosarak-jaccard"].representation == "sparse_bit"
    assert datasets["lastfm-64-dot"].query_count == 50000


def test_metric_data_units_include_l1_reuse_of_l2_datasets():
    assert metric_data_unit_counts() == {
        "cosine": 30000,
        "l2": 21000,
        "l1": 21000,
        "hamming": 2000,
        "jaccard": 500,
        "ip": 50000,
    }
    assert sum(metric_data_unit_counts().values()) == 124500
