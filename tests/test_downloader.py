from vortex.downloader import DownloadPlan, build_download_plan, make_download_request


def test_download_plan_contains_configured_datasets_and_urls():
    plan = build_download_plan()

    assert isinstance(plan[0], DownloadPlan)
    assert {item.dataset for item in plan} == {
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
    assert plan[0].url.startswith("https://ann-benchmarks.com/")
    assert plan[0].destination.as_posix().endswith("data/ann_benchmarks/raw/glove-25-angular.hdf5")


def test_download_request_sets_user_agent_for_ann_benchmarks():
    request = make_download_request("https://ann-benchmarks.com/glove-25-angular.hdf5")

    assert request.get_header("User-agent").startswith("VORTEX/")
