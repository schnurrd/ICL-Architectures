from __future__ import annotations

import json

import pandas as pd
import pytest

from pfns.datasets import tabular_datasets

SUITE_ID = 457

SUITE_TABLE = pd.DataFrame(
    [
        # did, classes, rows, features
        (5, 2, 45_211, 14),  # smallest classification dataset, first by ID
        (10, 2, 150_000, 11),
        (20, 2, 129_880, 22),
        (30, 3, 78_053, 12),
        (40, 2, 76_000, 171),
        (50, 2, 71_518, 48),
        (70, 0, 999_999, 10),  # regression task: never eligible, however large
    ],
    columns=["did", "NumberOfClasses", "NumberOfInstances", "NumberOfFeatures"],
)


@pytest.fixture
def suite_cache(tmp_path, monkeypatch):
    """Point the dataset cache at tmp_path and pre-seed the suite membership."""
    monkeypatch.setenv("OPENML_LOCAL_CACHE_DIRECTORY", str(tmp_path))
    (tmp_path / f"openml_suite_{SUITE_ID}_dids.json").write_text(
        json.dumps({"dids": SUITE_TABLE["did"].tolist()})
    )
    monkeypatch.setattr(
        tabular_datasets, "load_openml_list_cached", lambda dids: SUITE_TABLE.copy()
    )
    return tmp_path


def test_largest_n_is_applied_after_the_other_filters(suite_cache):
    """The 2 largest *among datasets that pass the feature cap*, not overall."""
    assert tabular_datasets.get_benchmark_suite_dids(suite_id=SUITE_ID, max_features=20) == [5, 10, 30]
    dids = tabular_datasets.get_benchmark_suite_dids(
        suite_id=SUITE_ID, max_features=20, largest_n=2
    )

    assert dids == [10, 30]
