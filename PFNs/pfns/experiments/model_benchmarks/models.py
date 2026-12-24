from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pfns.run_logger import (
    configured_checkpoint_path, download_model_from_wandb, is_valid_checkpoint, wandb_checkpoint_path,
)
from pfns.model.linear_attention import LinearAttention
from pfns.scripts.tabpfn_interface import load_model_workflow
from pfns.utils import get_default_device

from .model_registry import get_models_from_names
from .oracle_hidden_state_baseline import build_oracle_hidden_state_baseline


def _apply_linear_attention_state_update_override(
    model: Any,
    model_config: dict[str, Any],
) -> None:
    state_update_rule = model_config.get("linear_attention_state_update_rule")
    has_qk_norm_override = "linear_attention_qk_norm" in model_config
    if state_update_rule is None and not has_qk_norm_override:
        return

    normalized_rule = (
        None
        if state_update_rule is None
        else LinearAttention._normalize_state_update_rule(str(state_update_rule))
    )
    normalized_qk_norm = (
        None
        if not has_qk_norm_override
        else LinearAttention._normalize_qk_norm(
            model_config.get("linear_attention_qk_norm")
        )
    )
    layers = [m for m in model.modules() if isinstance(m, LinearAttention)]
    if not layers:
        raise ValueError(
            "linear_attention_state_update_rule/linear_attention_qk_norm "
            "override requires a model with "
            "pfns.model.linear_attention.LinearAttention layers."
        )

    for module in layers:
        if normalized_rule is not None:
            module.state_update_rule = normalized_rule
            ridge_lambda = float(
                model_config.get("linear_attention_ridge_lambda", module.ridge_lambda)
            )
            if ridge_lambda <= 0:
                raise ValueError(
                    "linear_attention_ridge_lambda override must be greater than 0."
                )
            module.ridge_lambda = ridge_lambda
            if normalized_rule != "linear":
                module.use_k_sum_normalization = False
                module.state_renormalization = None
                module.state_renormalization_target_norm = None
        if has_qk_norm_override:
            module.qk_norm = normalized_qk_norm


CheckpointManifest = dict[str, tuple[Path, str]]


def load_checkpoint_manifest(directory: Path) -> CheckpointManifest:
    """Index the release by registry key. A user may have downloaded only one model."""
    directory = directory.resolve()
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Download manifest.json from the same release as the checkpoints into {directory}.")
    data = json.loads(manifest.read_text())
    entries = data.get("models") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Expected a non-empty models list in {manifest}.")

    checkpoints = {}
    for entry in entries:
        try:
            name, filename, digest = entry["registry_key"], entry["file"], entry["sha256"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Expected registry_key, file and sha256 in {manifest}.") from exc
        if not all(isinstance(value, str) and value for value in (name, filename, digest)):
            raise ValueError(f"Invalid checkpoint entry in {manifest}.")
        if name in checkpoints:
            raise ValueError(f"Duplicate registry key {name!r} in {manifest}.")
        path = directory / filename
        if path.name != filename or path.resolve().parent != directory:
            raise ValueError(f"Expected a local filename for {name} in {manifest}.")
        checkpoints[name] = (path, digest)
    return checkpoints


def checkpoint_model_names(manifest: CheckpointManifest, requested: list[str] | None) -> list[str]:
    """Translate release filenames to registry keys before model selection and sharding."""
    if not requested:
        return list(manifest)
    names = []
    for model in requested:
        if model in manifest:
            names.append(model)
            continue
        matches = [key for key, (path, _) in manifest.items() if path.name == model]
        if len(matches) != 1:
            raise ValueError(f"Expected a unique filename or registry key in manifest.json for {model!r}.")
        names.append(matches[0])
    return names


def use_local_checkpoints(
    models: dict[str, dict[str, Any]],
    manifest: CheckpointManifest | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve selected models from a release or the W&B cache without changing the registry."""
    local = models.copy()
    for name, config in models.items():
        if manifest is not None and config.get("runner") != "baseline":
            if name not in manifest:
                raise ValueError(f"{name} is missing from manifest.json. Select a released model with --models.")
            path, digest = manifest[name]
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint for {name} at {path}. Download it or select available files with --models."
                )
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"SHA-256 mismatch for {name} at {path}.")
        elif run_path := config.get("wandb_run_id"):
            path = configured_checkpoint_path(config) or wandb_checkpoint_path(run_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"--no-wandb expected {name} at {path}. For released weights, use --checkpoint-dir."
                )
            if not is_valid_checkpoint(path, run_path.rstrip("/").split("/")[-1]):
                raise ValueError(f"Cannot verify that {path} belongs to W&B run {run_path}.")
        else:
            continue
        local[name] = dict(config, base_path=str(path.parent), checkpoint_name=path.name)
        local[name].pop("wandb_run_id", None)
        local[name].pop("destination_path", None)
    return local


def get_release_models(directory: Path, requested: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Resolve and verify a notebook selection using the same rules as the benchmark scripts."""
    manifest = load_checkpoint_manifest(directory)
    names = checkpoint_model_names(manifest, requested)
    return use_local_checkpoints(get_models_from_names(names), manifest)


def load_models_for_benchmark(
    models_to_compare: dict[str, dict[str, Any]],
    *,
    device: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved_device = device or get_default_device()
    models: dict[str, Any] = {}
    configs: dict[str, Any] = {}

    for model_name, model_config in models_to_compare.items():
        base_path = model_config.get("base_path", ".")
        checkpoint_name = model_config.get("checkpoint_name", "checkpoint.pt")

        if model_config.get("wandb_run_id"):
            destination = configured_checkpoint_path(model_config)
            target_path = download_model_from_wandb(
                model_config["wandb_run_id"],
                destination_path=str(destination) if destination else None,
            )
            base_path = os.path.dirname(target_path)
            checkpoint_name = os.path.basename(target_path)

        model, config, _ = load_model_workflow(
            name=checkpoint_name,
            base_path=base_path,
            device=resolved_device,
            high_cardinality_categorical_threshold=model_config.get(
                "high_cardinality_categorical_threshold"
            ),
            make_causal=bool(model_config.get("make_causal", False)),
            make_non_causal=bool(model_config.get("make_non_causal", False)),
            deltanet_beta_decay=model_config.get("deltanet_beta_decay"),
            deltanet_beta_decay_t0=model_config.get("deltanet_beta_decay_t0"),
        )
        _apply_linear_attention_state_update_override(model, model_config)
        if model_config.get("oracle_hidden_state_baseline"):
            model = build_oracle_hidden_state_baseline(
                base_model=model,
                base_config=config,
                model_config=model_config,
            )
        model.eval()
        models[model_name] = model
        configs[model_name] = config

    return models, configs
