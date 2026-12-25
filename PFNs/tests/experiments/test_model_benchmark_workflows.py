from __future__ import annotations

import pandas as pd
import pytest
import torch
from sklearn.base import clone, is_classifier

from configs.fla.fla_config import get_config
from pfns import run_evaluation_cli
from pfns.experiments.model_benchmarks.io import (
    load_seq_len_batches,
    save_dataframe_bundle,
    save_seq_len_batches,
)
from pfns.experiments.model_benchmarks.model_registry import get_models_from_names
from pfns.experiments.model_benchmarks.models import (
    load_models_for_benchmark,
)
from pfns.experiments.model_benchmarks.real_world_benchmarks import OPENCC_BENCHMARK
from pfns.experiments.model_benchmarks.real_world_presets import get_real_world_preset
from pfns.experiments.model_benchmarks.workflows import (
    aggregate_real_world_results_from_bundles,
    build_real_world_run_metadata,
    load_cached_real_world_results_for_preset,
    merge_seq_len_model_results,
    real_world_bundle_is_compatible,
    real_world_model_hash,
    seq_len_bundle_is_compatible,
    single_model_seq_len_result_from_bundle,
)
from pfns.scripts.tabpfn_interface import TabPFNClassifier


def test_failed_batch_save_keeps_cache_readable(tmp_path, monkeypatch):
    save_seq_len_batches([], tmp_path)

    def fail(payload, path):
        path.write_bytes(b"incomplete")
        assert load_seq_len_batches(tmp_path) == []
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        save_seq_len_batches([], tmp_path)
    assert load_seq_len_batches(tmp_path) == []


@pytest.mark.parametrize("final_state", [False, True])
def test_deltanet_eval_only_decay_in_both_benchmarks(tmp_path, monkeypatch, final_state):
    base = "Non_Causal_DeltaNet" if final_state else "DeltaNet_Comb_ST"
    name = base + "_online_inverse_eval_only"
    config = get_config(
        model_type="deltanet", hidden_size=32, final_state_readout=final_state,
        config_kwargs_override={"num_hidden_layers": 1}, use_short_conv=True,
    )
    torch.save(
        {"config": config.to_dict(), "model_state_dict": config.model.create_model().state_dict()},
        tmp_path / "checkpoint.pt",
    )
    entry = get_models_from_names([name])[name]
    del entry["wandb_run_id"]
    entry["base_path"] = str(tmp_path)
    models, _ = load_models_for_benchmark({name: entry}, device="cpu")
    saved = torch.load(tmp_path / "checkpoint.pt")["model_state_dict"]
    assert all(torch.equal(v, saved[k]) for k, v in models[name].state_dict().items())

    monkeypatch.setattr(TabPFNClassifier, "models_in_memory", {})
    monkeypatch.setattr(run_evaluation_cli, "get_real_world_benchmark_dataset_ids", lambda _: [])
    monkeypatch.setattr(run_evaluation_cli, "evaluate_on_openml", lambda **kw: kw["models"][0])
    classifier = run_evaluation_cli.run_evaluation(model_config=entry, device="cpu")
    for model in (models[name], classifier.model):
        backbone = model.transformer_layers
        assert (backbone.deltanet_beta_decay, backbone.deltanet_beta_decay_t0) == ("online_inverse", 256)

    # Direct classifier calls share a cache, so the two schedules must stay separate.
    original = TabPFNClassifier(base_path=tmp_path, device="cpu")
    changed = TabPFNClassifier(base_path=tmp_path, device="cpu", deltanet_beta_decay="online_inverse")
    assert original.model.transformer_layers.deltanet_beta_decay == "none"
    assert changed.model.transformer_layers.deltanet_beta_decay == "online_inverse"
    chunked = TabPFNClassifier(base_path=tmp_path, device="cpu", fla_cache_chunk_size=64)
    assert chunked.model.transformer_layers.cache_chunk_size == 64
    assert original.model.transformer_layers.cache_chunk_size is None

    estimator = clone(original)
    assert is_classifier(estimator)
    X, y = [[0], [1]], [0, 1]
    assert estimator.fit(X, y, categorical_feats=[0]).categorical_feats == (0,)
    assert estimator.fit(X, y).categorical_feats == ()


def test_real_world_cache_requires_matching_model_and_split_seed():
    experiment = get_real_world_preset("openml")["experiment"]
    experiment.update(benchmark="openml_large_dataset", n_splits=2)
    expected = build_real_world_run_metadata(experiment=experiment, device="cpu")
    bundle = {
        "metadata": expected.copy(),
        "dataframes": {"results": pd.DataFrame({"model": "M1", "dataset": "example", "split": [0, 1]})},
    }
    assert real_world_bundle_is_compatible(bundle, model_name="M1", expected_metadata=expected)
    assert not real_world_bundle_is_compatible(bundle, model_name="M2", expected_metadata=expected)
    bundle["metadata"] = build_real_world_run_metadata(
        experiment={**experiment, "random_state": 7}, device="cpu"
    )
    assert not real_world_bundle_is_compatible(bundle, model_name="M1", expected_metadata=expected)
    del bundle["metadata"]["random_state"]
    assert not real_world_bundle_is_compatible(bundle, model_name="M1", expected_metadata=expected)


@pytest.mark.parametrize("preset,datasets", [("openml", OPENCC_BENCHMARK), ("tabarena", range(38))])
def test_preset_tables_require_complete_results_for_seed_and_checkpoint(tmp_path, preset, datasets):
    experiment = get_real_world_preset(preset)["experiment"]
    experiment["random_state"] = 7
    models = {"M1": {"base_path": tmp_path}}
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"first")
    metadata = build_real_world_run_metadata(experiment=experiment, device="cpu")
    metadata["model_hash"] = real_world_model_hash("M1", models["M1"], experiment)
    results = pd.DataFrame(
        [("M1", dataset, split) for dataset in datasets for split in range(experiment["n_splits"])],
        columns=["model", "dataset", "split"],
    )

    def save(rows):
        save_dataframe_bundle(
            bundle_dir=tmp_path / "real_world" / "example_M1",
            dataframes={"results": rows, "summary": None, "per_dataset": None},
            run_metadata=metadata,
        )

    def load(seed=7):
        return load_cached_real_world_results_for_preset(
            preset, model_names=models, device="cpu", output_root=tmp_path, random_state=seed
        )

    save(results.iloc[:-experiment["n_splits"]])  # one whole dataset missing
    assert load()[1] == ["M1"]
    save(results)
    assert load(42)[1] == ["M1"]
    loaded, missing = load()
    assert not missing
    pd.testing.assert_frame_equal(loaded, results)
    checkpoint.write_bytes(b"second")
    assert load()[1] == ["M1"]


def test_seq_len_bundle_compatibility_and_merge():
    bundle = {
        "metric_table": {"M1": {"acc": {128: [0.8]}}},
        "timing_table": {"M1": {"forward_time_ms": {128: [1.0]}}},
        "memory_table": {"M1": {"context_size_mb": {128: [10.0]}}},
        "oom_errors": {"M1": [1024]},
        "metadata": {"device": "cpu"},
        "bundle_metadata": {"schema_version": "1.0"},
    }
    expected = {"device": "cpu"}

    assert seq_len_bundle_is_compatible(bundle, model_name="M1", expected_metadata=expected)
    assert not seq_len_bundle_is_compatible(bundle, model_name="M2", expected_metadata=expected)
    assert not seq_len_bundle_is_compatible(
        bundle,
        model_name="M1",
        expected_metadata={"device": "cuda"},
    )

    single = single_model_seq_len_result_from_bundle(bundle, model_name="M1")
    assert single["metadata"] == expected
    assert single["metric_table"] == bundle["metric_table"]
    merged = merge_seq_len_model_results(
        results_by_model={"M1": single},
        expected_run_metadata=expected,
        model_names=["M1"],
        experiment={"name": "exp"},
        model_bundle_paths={"M1": "bundle/path"},
    )

    assert merged["metric_df"]["value"].tolist() == [0.8]
    assert merged["timing_df"]["value"].tolist() == [1.0]
    assert merged["memory_df"]["value"].tolist() == [10.0]
    assert merged["results"]["oom_errors"] == {"M1": [1024]}
    assert merged["bundle_metadata"]["per_model_bundle_paths"]["M1"] == "bundle/path"


def test_aggregate_real_world_results_from_bundles():
    m1 = pd.DataFrame({"model": "M1", "dataset": "d1", "split": [0, 1], "accuracy": [0.8, 0.9]})
    m2 = pd.DataFrame({"model": "M2", "dataset": "d1", "split": [0, 1], "accuracy": [0.7, 0.75]})
    all_results, results_by_model = aggregate_real_world_results_from_bundles(
        {
            "M1": {"bundle": {"dataframes": {"results": m1}}},
            "M2": {"bundle": {"dataframes": {"results": m2}}},
        },
        expected_splits=2,
    )
    pd.testing.assert_frame_equal(all_results, pd.concat([m1, m2], ignore_index=True))
    assert set(results_by_model) == {"M1", "M2"}
