from __future__ import annotations

import os
import shutil
import tempfile
import typing as tp
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import base_config
from .utils import build_exp_outputs_path


@dataclass(frozen=True)
class WandbConfig(base_config.BaseConfig):
    project: str | None = None
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] | None = None
    mode: tp.Literal["online", "offline", "disabled"] = "online"
    dir: str | None = None
    log_every_n_steps: int = 10
    resume: str | None = None


class RunManager(tp.Protocol):
    run_id: str | None

    def log(self, metrics: dict[str, tp.Any], *, step: int | None = None) -> None: ...

    def log_evaluation(
        self,
        *,
        results: tp.Any,
        summary: tp.Any,
        per_dataset: tp.Any,
    ) -> None: ...

    def save_model(self, file_path: str, aliases: list[str] | None = None) -> None: ...

    def finish(self) -> None: ...


class NullRunManager:
    run_id = None

    def log(self, metrics: dict[str, tp.Any], *, step: int | None = None) -> None:
        return

    def log_evaluation(
        self,
        *,
        results: tp.Any,
        summary: tp.Any,
        per_dataset: tp.Any,
    ) -> None:
        return

    def save_model(self, file_path: str, aliases: list[str] | None = None) -> None:
        return

    def finish(self) -> None:
        return


def _init_wandb_run(
    wandb_config: WandbConfig,
    *,
    full_config: dict[str, tp.Any] | None = None,
    run_id: str | None = None,
    resume: str | None = None,
):
    import wandb

    init_kwargs: dict[str, tp.Any] = {
        "project": wandb_config.project,
        "entity": wandb_config.entity,
        "name": wandb_config.name,
        "group": wandb_config.group,
        "tags": wandb_config.tags,
        "mode": os.environ.get("WANDB_MODE", wandb_config.mode),
        "dir": wandb_config.dir,
    }
    if full_config is not None:
        init_kwargs["config"] = full_config
    if run_id is not None:
        init_kwargs["id"] = run_id
    if resume is not None:
        init_kwargs["resume"] = resume
    elif wandb_config.resume is not None:
        init_kwargs["resume"] = wandb_config.resume

    return wandb.init(
        **{k: v for k, v in init_kwargs.items() if v is not None}
    )


def _is_main_process() -> bool:
    if "LOCAL_RANK" in os.environ:
        return os.environ.get("LOCAL_RANK", "0") == "0"
    if "SLURM_PROCID" in os.environ:
        return os.environ.get("SLURM_PROCID", "0") == "0"
    if "RANK" in os.environ:
        return os.environ.get("RANK", "0") == "0"
    return True


class WandbRunManager:
    def __init__(
        self,
        wandb_config: WandbConfig,
        *,
        full_config: dict[str, tp.Any],
        run_id: str | None = None,
    ) -> None:
        if wandb_config.mode == "disabled":
            raise ValueError("WandbRunManager cannot be initialized with mode='disabled'.")

        import wandb

        self._wandb = wandb
        resume = "must" if run_id is not None else None
        self._run = _init_wandb_run(
            wandb_config,
            full_config=full_config,
            run_id=run_id,
            resume=resume,
        )
        self.run_id = None if self._run is None else self._run.id

        wandb.define_metric("trainer/global_step")
        wandb.define_metric("trainer/epoch")
        wandb.define_metric("step/*", step_metric="trainer/global_step")
        wandb.define_metric("epoch/*", step_metric="trainer/epoch")

    def log(self, metrics: dict[str, tp.Any], *, step: int | None = None) -> None:
        self._wandb.log(metrics, step=step)

        if self._run is not None:
             self._run.summary.update(metrics)

    def log_evaluation(
        self,
        *,
        results: tp.Any,
        summary: tp.Any,
        per_dataset: tp.Any,
    ) -> None:
        if self._run is None:
            print("wandb.init returned None; skipping evaluation logging.")
            return

        if summary is not None and not summary.empty:
            metrics = {}
            for model in summary.index:
                safe_model = model.replace(" ", "_").replace("/", "_")
                row = summary.loc[model]
                metrics[f"eval/{safe_model}/accuracy_mean"] = float(row["accuracy_mean"])
                metrics[f"eval/{safe_model}/accuracy_std"] = float(row["accuracy_std"])
                metrics[f"eval/{safe_model}/roc_auc_mean"] = float(row["roc_auc_mean"])
                metrics[f"eval/{safe_model}/roc_auc_std"] = float(row["roc_auc_std"])
                metrics[f"eval/{safe_model}/fit_time_mean"] = float(row["fit_time_mean"])
                metrics[f"eval/{safe_model}/predict_time_mean"] = float(row["predict_time_mean"])
            self._wandb.log(metrics)

        if per_dataset is not None and not per_dataset.empty:
            self._wandb.log({"eval/per_dataset": self._wandb.Table(dataframe=per_dataset)})

        if results is not None and not results.empty:
            self._wandb.log({"eval/raw_results": self._wandb.Table(dataframe=results)})

    def save_model(self, file_path: str, aliases: list[str] | None = None) -> None:
        if self._run is None:
            return

        artifact = self._wandb.Artifact(
            name=f"model-{self.run_id}",
            type="model",
            description="Trained model checkpoint",
        )
        artifact.add_file(file_path)
        self._run.log_artifact(artifact, aliases=aliases or [])
        print(f"WandbRunManager: Saved model artifact to wandb with aliases {aliases} under run id {self.run_id}.")

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()


def create_run_manager(
    wandb_config: WandbConfig | None,
    *,
    full_config: dict[str, tp.Any],
    run_id: str | None = None,
) -> RunManager:
    if wandb_config is None or wandb_config.mode == "disabled":
        return NullRunManager()
    if not _is_main_process():
        return NullRunManager()
    return WandbRunManager(wandb_config, full_config=full_config, run_id=run_id)


def wandb_checkpoint_path(run_path: str) -> Path:
    run_id = run_path.rstrip("/").split("/")[-1]
    return build_exp_outputs_path(
        Path(__file__), "wandb_model_checkpoints", run_id, "checkpoint.pt"
    )


def configured_checkpoint_path(model_config: dict[str, tp.Any]) -> Path | None:
    """Resolve the checkpoint file, leaving the default W&B cache to the downloader."""
    if model_config.get("wandb_run_id"):
        if model_config.get("destination_path"):
            return Path(model_config["destination_path"])
        if model_config.get("base_path") is None:
            return None
    return Path(model_config.get("base_path") or ".") / (
        model_config.get("checkpoint_name") or "checkpoint.pt"
    )


def latest_model_artifact(run: tp.Any) -> tuple[tp.Any | None, float | None]:
    """Return the model tagged latest and its creation time in Unix seconds."""
    artifact = next(
        (
            item
            for item in run.logged_artifacts()
            if item.type == "model" and "latest" in (getattr(item, "aliases", None) or ())
        ),
        None,
    )
    created_at = getattr(artifact, "created_at", None)
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except ValueError:
            return artifact, None
    if not isinstance(created_at, datetime):
        return artifact, None
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return artifact, created_at.timestamp()


def is_valid_checkpoint(path: Path, run_id: str | None = None) -> bool:
    """True if the file loads as a PFN checkpoint and, if a run id is given, was saved by that run."""
    try:
        checkpoint = torch.load(path, map_location="meta", weights_only=True)
    except Exception:
        return False
    return (
        isinstance(checkpoint, dict)
        and all(isinstance(checkpoint.get(key), dict) for key in ("model_state_dict", "config"))
        and (run_id is None or checkpoint["config"].get("wandb_run_id") == run_id)
    )


def download_model_from_wandb(
    run_path: str,
    destination_path: str | None = None,
) -> str:
    """Keep the newer checkpoint for this run. Never replace an unverified explicit destination."""
    import wandb

    print(f"Attempting to download model from wandb run: {run_path}")
    try:
        api = wandb.Api()
        run = api.run(run_path)
    except Exception as err:
        raise RuntimeError(
            f"Could not access the checkpoint of W&B run {run_path!r}. The trained "
            "checkpoints are not part of this release. Train the model with "
            "PFNs/pfns/run_training_cli.py (see the README) and point its entry in "
            "model_registry.py at the local checkpoint by replacing 'wandb_run_id' "
            "with 'base_path': '<checkpoint directory>'."
        ) from err

    destination = (
        Path(destination_path) if destination_path else wandb_checkpoint_path(run_path)
    )
    artifact, remote_time = latest_model_artifact(run)

    run_id = run_path.rstrip("/").split("/")[-1]

    def keep_local() -> bool:
        if not destination.is_file():
            return False
        if not is_valid_checkpoint(destination, run_id):
            if destination_path:
                raise ValueError(
                    f"Cannot verify that {destination} belongs to W&B run {run_path}. "
                    "The file was left untouched. Choose a different checkpoint path."
                )
            return False
        return remote_time is None or destination.stat().st_mtime >= remote_time

    if keep_local():
        print(f"Keeping {destination}. No newer W&B checkpoint found.")
        return str(destination)
    if artifact is None:
        raise FileNotFoundError(f"No suitable model artifact found in run {run_path}.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp_dir:
        download_root = Path(tmp_dir) / "download"
        download_root.mkdir()
        download_dir = Path(artifact.download(root=str(download_root)))
        candidates = [path for path in download_dir.rglob("*") if path.is_file()]
        if len(candidates) > 1:
            candidates = [
                path
                for path in candidates
                if path.suffix.lower() in {".pt", ".pth", ".ckpt", ".cpkt", ".bin"}
            ]
        if not candidates:
            raise FileNotFoundError(f"No suitable checkpoint found in run {run_path}.")
        if len(candidates) != 1:
            raise ValueError(f"Multiple checkpoints in run {run_path}. Cannot select one safely.")
        source = candidates[0]

        staged = Path(tmp_dir) / "checkpoint.pt"
        shutil.copyfile(source, staged)
        if not is_valid_checkpoint(staged, run_id):
            raise ValueError(f"Downloaded checkpoint is invalid or does not match W&B run {run_path}.")
        if remote_time is not None:
            os.utime(staged, (remote_time, remote_time))
        if keep_local():
            print(f"Keeping {destination}. Local checkpoint changed during download.")
            return str(destination)
        os.replace(staged, destination)
    print(f"Downloaded {source.name} to {destination}")
    return str(destination)
