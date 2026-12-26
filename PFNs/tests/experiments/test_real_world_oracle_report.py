from __future__ import annotations

import pandas as pd
import pytest

from pfns.experiments.model_benchmarks.io import save_dataframe_bundle
from pfns.experiments.model_benchmarks.real_world_oracle_report import (
    build_delta_table,
    build_split_table,
    check_comparable,
    find_arm_bundles,
)

BASE_EXPERIMENT = {
    "benchmark": "tabarena_full",
    "max_samples": 1_000_000,
    "max_features": 20,
    "max_classes": 10,
    "n_splits": 2,
    "batch_size_inference": 32,
    "n_ensemble_configurations": 10,
    "preprocess_transforms": ["none", "power"],
    "sample_order_permutation": True,
    "random_state": 42,
}


def make_results(
    model: str,
    *,
    datasets: dict[str, tuple[int, list[float]]],
) -> pd.DataFrame:
    rows = []
    for dataset, (num_rows, roc_aucs) in datasets.items():
        for split, roc_auc in enumerate(roc_aucs):
            rows.append(
                {
                    "split": split,
                    "accuracy": roc_auc - 0.05,
                    "roc_auc": roc_auc,
                    "log_loss": 1.0 - roc_auc,
                    "ece": 0.01,
                    "fit_time": 0.0,
                    "predict_time": 1.0,
                    "dataset_num_rows": num_rows,
                    "model": model,
                    "dataset": dataset,
                }
            )
    return pd.DataFrame(rows)


def write_bundle(root, name: str, results: pd.DataFrame, experiment: dict | None = None):
    experiment = experiment or BASE_EXPERIMENT
    return save_dataframe_bundle(
        dataframes={"results": results, "summary": None, "per_dataset": None},
        bundle_dir=root / "real_world" / name,
        experiment=experiment,
        run_metadata={**experiment, "device": "cuda:0"},
    )


@pytest.fixture
def output_root(tmp_path):
    write_bundle(
        tmp_path,
        "run_baseline",
        make_results(
            "baseline",
            datasets={"big": (100, [0.80, 0.82]), "small": (50, [0.70, 0.72])},
        ),
    )
    write_bundle(
        tmp_path,
        "run_oracle",
        make_results(
            "oracle",
            datasets={"big": (100, [0.85, 0.89]), "small": (50, [0.71, 0.71])},
        ),
    )
    return tmp_path


def test_largest_five_reuses_only_matching_full_runs(tmp_path):
    largest = dict(BASE_EXPERIMENT, benchmark="tabarena_largest_5")
    datasets = {f"d{i}": (100 + i, [0.85, 0.89]) for i in range(5)}
    results = make_results("oracle", datasets=datasets)
    write_bundle(tmp_path, "largest", results, largest)
    write_bundle(tmp_path, "incomplete", results.iloc[:2], largest)
    full = make_results("baseline", datasets={**datasets, "small": (50, [0.70, 0.72])})
    write_bundle(tmp_path, "full", full)
    write_bundle(tmp_path, "other_seed", full.assign(model="other"), dict(BASE_EXPERIMENT, random_state=7))
    write_bundle(tmp_path, "partial", results.iloc[:-1].assign(model="partial"))

    arms = find_arm_bundles(
        ["oracle", "baseline", "other", "partial"], output_root=tmp_path, benchmark="tabarena_largest_5"
    )
    assert set(arms) == {"oracle", "baseline"}
    table = build_split_table(arms)
    assert set(table["dataset"]) == set(datasets)
    assert set(table["model"]) == {"baseline", "oracle"}


def test_build_delta_table_pairs_within_fold(output_root):
    arms = find_arm_bundles(["baseline", "oracle"], output_root=output_root)

    deltas = build_delta_table(
        build_split_table(arms), arm="oracle", baseline="baseline"
    )

    big = deltas.set_index("dataset").loc["big"]
    assert big["delta"] == pytest.approx(0.06)  # mean of (0.05, 0.07)
    assert big["n_folds"] == 2
    small = deltas.set_index("dataset").loc["small"]
    assert small["delta"] == pytest.approx(0.0)  # mean of (0.01, -0.01)


def test_warns_when_mixing_legacy_and_float32_ensembles(output_root):
    arms = find_arm_bundles(["baseline", "oracle"], output_root=output_root)
    assert not check_comparable(arms)
    arms["oracle"].experiment["ensemble_averaging"] = "float32"
    assert any("ensemble_averaging" in warning for warning in check_comparable(arms))
