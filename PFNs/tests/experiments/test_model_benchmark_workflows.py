from __future__ import annotations

import pandas as pd
import pytest
import torch
from sklearn.base import clone, is_classifier

from configs.fla.fla_config import get_config
from pfns import run_evaluation_cli
from pfns.experiments.model_benchmarks.io import save_dataframe_bundle
from pfns.experiments.model_benchmarks.model_registry import get_models_from_names
from pfns.experiments.model_benchmarks.models import (
    _apply_linear_attention_state_update_override,
    load_models_for_benchmark,
)
from pfns.experiments.model_benchmarks.real_world_presets import get_real_world_preset
from pfns.experiments.model_benchmarks.workflows import (
    aggregate_real_world_results_from_bundles,
    build_real_world_run_metadata,
    build_seq_len_run_metadata,
    load_cached_real_world_results_for_preset,
    merge_seq_len_model_results,
    real_world_bundle_is_compatible,
    real_world_model_hash,
    seq_len_bundle_is_compatible,
    single_model_seq_len_result_from_bundle,
)
from pfns.model.linear_attention import LinearAttention
from pfns.scripts.tabpfn_interface import TabPFNClassifier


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
    estimator.fit(X, y, categorical_feats=[0])
    assert estimator.fit(X, y).categorical_feats == ()


def test_build_seq_len_run_metadata():
    experiment = {
        "seqlen_list": [128, 256],
        "num_features": 10,
        "num_classes": 5,
        "num_test_samples": 100,
        "num_repetitions": 7,
        "only_numerical_features": True,
        "data_generation_seed": 42,
    }
    metadata = build_seq_len_run_metadata(experiment=experiment, device="cpu")
    assert metadata == {
        "seqlen_list": [128, 256],
        "num_features": 10,
        "num_classes": 5,
        "number_of_test_samples": 100,
        "number_of_repetitions": 7,
        "only_numerical_features": True,
        "device": "cpu",
        "data_generation_seed": 42,
    }


def test_build_real_world_run_metadata_preserves_transform_order():
    experiment = {
        "benchmark": "opencc",
        "max_samples": 1000,
        "max_features": 20,
        "max_classes": 10,
        "n_splits": 5,
        "batch_size_inference": 32,
        "n_ensemble_configurations": 16,
        "preprocess_transforms": ["robust", "none", "power"],
        "sample_order_permutation": True,
        "fla_cache_chunk_size": None,
    }
    metadata = build_real_world_run_metadata(experiment=experiment, device="cuda:0")
    assert metadata["preprocess_transforms"] == experiment["preprocess_transforms"]
    assert metadata["device"] == "cuda:0"


def test_real_world_cache_requires_matching_split_seed():
    experiment = get_real_world_preset("openml")["experiment"]
    experiment.update(benchmark="openml_large_dataset", n_splits=2)
    expected = build_real_world_run_metadata(experiment=experiment, device="cpu")
    bundle = {
        "metadata": build_real_world_run_metadata(
            experiment={**experiment, "random_state": 7}, device="cpu"
        ),
        "dataframes": {"results": pd.DataFrame({"model": "M1", "dataset": "example", "split": [0, 1]})},
    }
    assert real_world_bundle_is_compatible(bundle, model_name="M1", expected_metadata=bundle["metadata"])
    assert not real_world_bundle_is_compatible(bundle, model_name="M1", expected_metadata=expected)
    del bundle["metadata"]["random_state"]
    assert not real_world_bundle_is_compatible(
        bundle, model_name="M1", expected_metadata=expected
    )


def test_preset_tables_load_only_the_requested_seed_and_checkpoint(tmp_path):
    experiment = get_real_world_preset("openml")["experiment"]
    experiment["random_state"] = 7
    models = {"M1": {"base_path": tmp_path}}
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"first")
    metadata = build_real_world_run_metadata(experiment=experiment, device="cpu")
    metadata["model_hash"] = real_world_model_hash("M1", models["M1"], experiment)
    results = pd.DataFrame(
        {"model": "M1", "dataset": "example", "split": range(experiment["n_splits"])}
    )
    save_dataframe_bundle(
        bundle_dir=tmp_path / "real_world" / "example_M1",
        dataframes={"results": results, "summary": None, "per_dataset": None},
        run_metadata=metadata,
    )
    kwargs = dict(model_names=models, device="cpu", output_root=tmp_path)
    _, missing = load_cached_real_world_results_for_preset("openml", **kwargs)
    assert missing == ["M1"]
    loaded, missing = load_cached_real_world_results_for_preset(
        "openml", random_state=7, **kwargs
    )
    assert not missing
    pd.testing.assert_frame_equal(loaded, results)
    checkpoint.write_bytes(b"second")
    _, missing = load_cached_real_world_results_for_preset("openml", random_state=7, **kwargs)
    assert missing == ["M1"]


def test_seq_len_bundle_compatibility_and_extract_single_model():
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
    assert list(single["metric_table"].keys()) == ["M1"]
    assert single["metadata"]["device"] == "cpu"


def test_merge_seq_len_model_results_materializes_dataframes():
    model_result = {
        "schema_version": "1.0",
        "metric_table": {"M1": {"acc": {128: [0.8]}}},
        "timing_table": {"M1": {"forward_time_ms": {128: [1.0]}}},
        "memory_table": {"M1": {"context_size_mb": {128: [10.0]}}},
        "oom_errors": {"M1": []},
        "metadata": {"device": "cpu"},
    }
    merged = merge_seq_len_model_results(
        results_by_model={"M1": model_result},
        expected_run_metadata={"device": "cpu"},
        model_names=["M1"],
        experiment={"name": "exp"},
        model_bundle_paths={"M1": "bundle/path"},
    )

    assert not merged["metric_df"].empty
    assert not merged["timing_df"].empty
    assert not merged["memory_df"].empty
    assert merged["bundle_metadata"]["per_model_bundle_paths"]["M1"] == "bundle/path"


def test_real_world_bundle_compatibility():
    results_df = pd.DataFrame({"model": ["M1"], "dataset": ["d1"], "split": [0]})
    bundle = {
        "dataframes": {"results": results_df},
        "metadata": {"benchmark": "opencc"},
    }
    assert real_world_bundle_is_compatible(
        bundle,
        model_name="M1",
        expected_metadata={"benchmark": "opencc"},
    )
    assert not real_world_bundle_is_compatible(
        bundle,
        model_name="M2",
        expected_metadata={"benchmark": "opencc"},
    )


def test_aggregate_real_world_results_from_bundles():
    m1 = pd.DataFrame(
        {
            "model": ["M1", "M1"],
            "dataset": ["d1", "d1"],
            "split": [0, 1],
            "accuracy": [0.8, 0.9],
        }
    )
    m2 = pd.DataFrame(
        {
            "model": ["M2", "M2"],
            "dataset": ["d1", "d1"],
            "split": [0, 1],
            "accuracy": [0.7, 0.75],
        }
    )
    all_results, results_by_model = aggregate_real_world_results_from_bundles(
        {
            "M1": {"bundle": {"dataframes": {"results": m1}}},
            "M2": {"bundle": {"dataframes": {"results": m2}}},
        },
        expected_splits=2,
    )
    assert len(all_results) == 4
    assert set(results_by_model) == {"M1", "M2"}


def test_aggregate_real_world_results_split_mismatch_raises():
    bad = pd.DataFrame(
        {
            "model": ["M1", "M1"],
            "dataset": ["d1", "d1"],
            "split": [0, 0],
        }
    )
    with pytest.raises(RuntimeError, match="Split count mismatch"):
        aggregate_real_world_results_from_bundles(
            {"M1": {"bundle": {"dataframes": {"results": bad}}}},
            expected_splits=2,
        )


def test_linear_attention_state_update_override_rejects_nonpositive_ridge_lambda():
    model = LinearAttention(d_model=8, num_heads=2, mlp_hidden_dim=16)

    with pytest.raises(ValueError, match="linear_attention_ridge_lambda"):
        _apply_linear_attention_state_update_override(
            model,
            {
                "linear_attention_state_update_rule": "ridge",
                "linear_attention_ridge_lambda": 0.0,
            },
        )
