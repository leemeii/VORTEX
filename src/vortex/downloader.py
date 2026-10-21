from __future__ import annotations

import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from vortex.datasets import get_ann_datasets


DEFAULT_RAW_DATA_DIR = Path("data/ann_benchmarks/raw")
BASE_HDF5_URL = "https://ann-benchmarks.com"


@dataclass(frozen=True)
class DownloadPlan:
    dataset: str
    url: str
    destination: Path


@dataclass(frozen=True)
class DownloadResult:
    dataset: str
    destination: Path
    status: str
    bytes_written: int


def build_download_plan(raw_dir: Path = DEFAULT_RAW_DATA_DIR) -> tuple[DownloadPlan, ...]:
    return tuple(
        DownloadPlan(
            dataset=dataset.name,
            url=f"{BASE_HDF5_URL}/{dataset.name}.hdf5",
            destination=raw_dir / f"{dataset.name}.hdf5",
        )
        for dataset in get_ann_datasets()
    )


def download_datasets(raw_dir: Path = DEFAULT_RAW_DATA_DIR, overwrite: bool = False) -> tuple[DownloadResult, ...]:
    results = []
    raw_dir.mkdir(parents=True, exist_ok=True)
    for item in build_download_plan(raw_dir):
        if item.destination.exists() and not overwrite:
            results.append(
                DownloadResult(
                    dataset=item.dataset,
                    destination=item.destination,
                    status="skipped",
                    bytes_written=item.destination.stat().st_size,
                )
            )
            continue
        tmp_path = item.destination.with_suffix(item.destination.suffix + ".part")
        with urllib.request.urlopen(make_download_request(item.url)) as response, tmp_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        tmp_path.replace(item.destination)
        results.append(
            DownloadResult(
                dataset=item.dataset,
                destination=item.destination,
                status="downloaded",
                bytes_written=item.destination.stat().st_size,
            )
        )
    return tuple(results)


def make_download_request(url: str) -> urllib.request.Request:
    return urllib.request.Request(
        url,
        headers={
            "User-Agent": "VORTEX/0.1 ANN-Benchmarks dataset downloader",
        },
    )
