#!/usr/bin/env python3
"""
Config for the models retrained on datasets from the TabICLv2 prior with up to 100 features.
Everything that is not set here is the same as for the main models of the paper.
"""

from __future__ import annotations

from dataclasses import replace

from configs.fla import fla_config
from configs.linear_attention import linear_attention_config
from configs.transformer import transformer_config
from pfns.priors.pregenerated import PregeneratedPriorConfig
from pfns.train import MainConfig

MAX_NUM_FEATURES = 100

DELTA_FS = {"model_type": "deltanet", "final_state_readout": True}
DECAY = {"deltanet_beta_decay": "online_inverse", "deltanet_beta_decay_t0": 256}

# Main config of the model, its arguments and the learning rate for this prior.
MODELS = {
    "softmax": (transformer_config, {}, 1e-4),
    "linear_non_causal": (linear_attention_config, {"use_final_norm": False}, 3e-4),
    "delta": (fla_config, {"model_type": "deltanet"}, 3e-4),
    "delta_fs": (fla_config, DELTA_FS, 3e-4),
    "delta_fs_decay": (fla_config, DELTA_FS | DECAY, 3e-4),
}


def get_config(
    config_index: int = 0,
    model: str = "delta_fs_decay",
    data_dir: str = "exp_outputs/tabicl_prior",
) -> MainConfig:
    base_config, base_kwargs, lr = MODELS[model]
    config = base_config.get_config(config_index, **base_kwargs)
    return replace(
        config,
        priors=[PregeneratedPriorConfig(data_dir=data_dir)],
        batch_shape_sampler=replace(config.batch_shape_sampler, max_num_features=MAX_NUM_FEATURES),
        model=replace(
            config.model,
            # The prior does not tell which features are categorical.
            encoder=replace(config.model.encoder, use_categorical_encoder=False),
            features_per_group=MAX_NUM_FEATURES,
        ),
        optimizer=replace(config.optimizer, lr=lr),
        # No dataset is repeated, so the training loss is already measured on unseen datasets.
        validation_period=None,
        num_workers=2,  # reading the datasets is fast
        wandb=replace(config.wandb, project="tabicl_prior", name=model),
    )
