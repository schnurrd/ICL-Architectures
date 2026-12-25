import hashlib
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from pfns import run_evaluation_cli
from pfns.experiments.model_benchmarks.model_registry import get_models_from_names
from pfns.experiments.model_benchmarks.models import get_release_models
from pfns.experiments.model_benchmarks.real_world_presets import get_real_world_preset


def test_experiment_seed_controls_evaluation_splits():
    experiment = {**get_real_world_preset("openml")["experiment"], "random_state": 7}
    with patch.object(run_evaluation_cli, "run_evaluation") as evaluate:
        run_evaluation_cli.run_real_world_model_from_config(
            model_config={"baseline_name": "RandomForest", "random_state": 42}, experiment=experiment
        )
    assert evaluate.call_args.kwargs["random_state"] == 7


def test_release_checkpoint_preserves_evaluation_settings(tmp_path):
    name = "equal_params:Transformer_Comb_ST"
    original = get_models_from_names([name])[name]
    path = tmp_path / "softmax.pt"
    path.write_bytes(b"weights")
    entry = {"registry_key": name, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    missing = dict(entry, registry_key="Non_Causal_DeltaNet", file="missing.pt")
    (tmp_path / "manifest.json").write_text(json.dumps({"models": [entry, missing]}))
    local = get_release_models(tmp_path, [path.name])
    assert list(local) == [name]
    assert local[name]["checkpoint_name"] == path.name and local[name]["base_path"] == str(tmp_path)
    assert local[name]["eval_autocast_dtype"] == "fp16" and "wandb_run_id" not in local[name]
    assert get_models_from_names([name])[name] == original
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        get_release_models(tmp_path)
    with pytest.raises(ValueError, match="DeltaNet_Comb_ST"):
        get_release_models(tmp_path, ["DeltaNet_Comb_ST"])


@pytest.mark.parametrize("script", ["run_real_world_experiments.py", "run_synthetic_seq_len_experiments.py"])
def test_benchmark_rejects_wrong_release_weights(script, tmp_path, monkeypatch):
    entry = {"registry_key": "Non_Causal_DeltaNet", "file": "delta.pt", "sha256": "0" * 64}
    (tmp_path / "manifest.json").write_text(json.dumps({"models": [entry]}))
    (tmp_path / "delta.pt").write_bytes(b"wrong model")
    monkeypatch.setattr(sys, "argv", [script, "--checkpoint-dir", str(tmp_path), "--models", "delta.pt"])
    monkeypatch.setattr("pfns.utils.build_exp_outputs_path", lambda *args: tmp_path)
    with patch("wandb.Api", side_effect=AssertionError("unexpected W&B access")):
        with pytest.raises(ValueError, match="SHA-256 mismatch.*Non_Causal_DeltaNet"):
            runpy.run_path(str(Path(__file__).parents[1] / "notebooks" / script), run_name="__main__")


def test_incomplete_real_world_results_are_not_cached(tmp_path, monkeypatch):
    script = "run_real_world_experiments.py"
    (tmp_path / "softmax.pt").write_bytes(b"weights")
    entry = {"registry_key": "equal_params:Transformer_Comb_ST", "file": "softmax.pt",
             "sha256": hashlib.sha256(b"weights").hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps({"models": [entry]}))
    results = pd.DataFrame({"dataset": ["example"] * 5, "split": range(5)})
    monkeypatch.setattr(run_evaluation_cli, "run_real_world_model_from_config", lambda **kwargs: results)
    monkeypatch.setattr("pfns.utils.build_exp_outputs_path", lambda *args: tmp_path)
    monkeypatch.setattr(sys, "argv", [script, "--checkpoint-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="incomplete"):
        runpy.run_path(str(Path(__file__).parents[1] / "notebooks" / script), run_name="__main__")
    assert not (tmp_path / "real_world").exists()
