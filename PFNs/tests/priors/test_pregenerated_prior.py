import json

import pytest
import torch

from configs.tabicl_prior.tabicl_prior_config import MODELS, get_config
from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.pregenerated import PregeneratedPriorConfig
from pfns.priors.prior import Batch

ROWS = 10


def test_prior_without_batch_index():
    def get_batch(*, batch_size, seq_len, num_features, single_eval_pos):
        x = torch.zeros(batch_size, seq_len, num_features)
        return Batch(x=x, y=x[..., 0], target_y=x[..., 0])

    sampler = BatchShapeSamplerConfig(batch_size=2, max_seq_len=ROWS)
    loader = StandardDataLoader(get_batch, 1, sampler.sample_batch_shape, num_workers=0)
    loader.model = None
    assert next(iter(loader)).y.shape == (2, ROWS)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_every_dataset_is_read_once_and_in_order(num_workers, tmp_path):
    datasets = [(torch.randn(ROWS, 1 + i % 5).half(), torch.randint(0, 3, (ROWS,))) for i in range(24)]
    for shard_index in range(3):
        x, y = zip(*datasets[8 * shard_index : 8 * (shard_index + 1)])
        shard = {
            "x": torch.cat([features.T for features in x]),
            "y": torch.stack(y).to(torch.uint8),
            "num_features": torch.tensor([features.shape[1] for features in x]),
        }
        torch.save(shard, tmp_path / f"shard_{shard_index:05d}.pt")
    (tmp_path / "settings.json").write_text(json.dumps({"datasets_per_shard": 8}))

    loader = StandardDataLoader(
        get_batch_method=PregeneratedPriorConfig(data_dir=str(tmp_path)).create_get_batch_method(),
        num_steps=6,
        batch_shape_sampler_function=BatchShapeSamplerConfig(batch_size=2, max_seq_len=ROWS).sample_batch_shape,
        num_workers=num_workers,
        persistent_workers=True,
    )
    loader.model = None
    batches = [batch for _ in range(2) for batch in loader]  # two epochs of 6 x 2 datasets

    assert len(batches) == 12
    for i, (x, y) in enumerate(datasets):
        batch = batches[i // 2]
        num_features = x.shape[1]
        assert torch.equal(batch.x[i % 2, :, :num_features], x.float())
        assert (batch.x[i % 2, :, num_features:] == 0).all()
        assert torch.equal(batch.y[i % 2], y.float())


def test_all_models_use_each_generated_dataset_once():
    for name in MODELS:
        config = get_config(model=name)
        assert config.batch_shape_sampler == get_config().batch_shape_sampler
        assert config.epochs * config.steps_per_epoch * config.batch_shape_sampler.batch_size == 6_400_000
