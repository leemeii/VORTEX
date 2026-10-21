from vortex.metrics import ranking_key


def test_distance_metrics_use_negative_distance_as_ranking_key():
    assert ranking_key("l1", [0.0, 0.0], [1.0, 2.0]) == -3.0
    assert ranking_key("l2", [0.0, 0.0], [3.0, 4.0]) == -5.0
    assert ranking_key("hamming", [1, 0, 1], [1, 1, 0]) == -2.0


def test_similarity_metrics_keep_similarity_as_ranking_key():
    assert ranking_key("ip", [1.0, 2.0], [3.0, 4.0]) == 11.0
    assert ranking_key("cosine", [1.0, 0.0], [2.0, 0.0]) == 1.0
    assert ranking_key("jaccard", [1, 2, 3], [2, 3, 4]) == 0.5
