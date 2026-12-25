from __future__ import annotations

import pandas as pd

from pfns.datasets.tabular_datasets import get_benchmark_suite_dids
from pfns.datasets.tabular_datasets import open_cc_dids as OPENCC_BENCHMARK

# Offline table checks use the classification subsets of TabArena v0.1 (OpenML suite 457).
BENCHMARK_DATASET_COUNTS = {
    "opencc": len(OPENCC_BENCHMARK),
    "openml_large_dataset": 1,
    "tabarena_full": 38,
    "tabarena_medium": 16,
    "tabarena_largest_5": 5,
}
BENCHMARK_CHOICES = list(BENCHMARK_DATASET_COUNTS)


def get_real_world_benchmark_dataset_ids(benchmark: str) -> list[int]:
    if benchmark == "opencc":
        return list(OPENCC_BENCHMARK)
    if benchmark == "openml_large_dataset":
        return [1461]
    if benchmark == "tabarena_full":
        return get_benchmark_suite_dids(
            suite_id=457,
            max_features=None,
        )
    if benchmark == "tabarena_medium":
        return get_benchmark_suite_dids(
            suite_id=457,
            min_samples=10_000,
            max_samples=None,
            max_features=None,
        )
    if benchmark == "tabarena_largest_5":
        return get_benchmark_suite_dids(
            suite_id=457,
            max_features=None,
            largest_n=5,
        )

    supported = ", ".join(BENCHMARK_CHOICES)
    raise ValueError(f"Benchmark must be one of: {supported}.")


def get_real_world_benchmark_dataset_count(benchmark: str) -> int:
    return len(get_real_world_benchmark_dataset_ids(benchmark))


def has_complete_folds(results: pd.DataFrame, folds: int) -> bool:
    """Each dataset must have exactly one row per fold for a single model."""
    return (
        not results.empty
        and {"dataset", "split"}.issubset(results.columns)
        and results["dataset"].notna().all()
        and len(results) == results["dataset"].nunique() * folds
        and results["split"].isin(range(folds)).all()
        and not results.duplicated(["dataset", "split"]).any()
    )
