import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pfns import run_evaluation_cli, run_training_cli
from pfns.experiments.model_benchmarks.real_world_presets import get_real_world_preset


@pytest.mark.parametrize("value, expected", [("false", False), ("TRUE", True), ("'false'", "false")])
def test_config_boolean(value, expected):
    assert run_training_cli.parse_config_arg(f"flag={value}") == ("flag", expected)


def test_experiment_seed_controls_evaluation_splits():
    experiment = {**get_real_world_preset("openml")["experiment"], "random_state": 7}
    with patch.object(run_evaluation_cli, "run_evaluation") as evaluate:
        run_evaluation_cli.run_real_world_model_from_config(
            model_config={"baseline_name": "RandomForest", "random_state": 42}, experiment=experiment
        )
    assert evaluate.call_args.kwargs["random_state"] == 7


def test_continue_from_wandb_trains_outside_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(run_training_cli, "load_config_from_python", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["cli", "config.py", "--continue-from-wandb", "team/project/abc",
                                      "--checkpoint-save-load-prefix", str(tmp_path)])
    with patch.object(run_training_cli, "download_model_from_wandb", side_effect=RuntimeError("stop")) as download:
        with pytest.raises(RuntimeError, match="stop"):
            run_training_cli.main()
    assert download.call_args.kwargs["destination_path"] == str(tmp_path / "abc" / "checkpoint.pt")


@pytest.mark.parametrize("script", ["run_real_world_experiments.py", "run_synthetic_seq_len_experiments.py"])
def test_benchmark_offline_requires_local_checkpoint(script, tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "notebooks" / script
    monkeypatch.setattr(sys, "argv", [script, "--no-wandb", "--models", "DeltaNet_Comb_ST"])
    monkeypatch.setattr("pfns.utils.build_exp_outputs_path", lambda *args: tmp_path)
    monkeypatch.setattr("pfns.run_logger.build_exp_outputs_path", lambda *args: tmp_path / "missing.pt")
    with patch("wandb.Api", side_effect=AssertionError("unexpected W&B access")):
        with pytest.raises(FileNotFoundError, match="--no-wandb.*DeltaNet_Comb_ST"):
            runpy.run_path(str(path), run_name="__main__")
