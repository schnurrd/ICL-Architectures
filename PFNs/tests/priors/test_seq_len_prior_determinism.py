import random

import numpy as np
import pytest
import torch

from pfns.experiments.model_benchmarks.evaluation import _set_data_generation_seed
from pfns.experiments.model_benchmarks.benchmark_batch_generators import (
    ClassCoverageBatchGenerator,
)
from tests.model.fla_test_utils import requires_cuda

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def _assert_same_batch(batch_a, batch_b):
    for name in ("x", "y", "target_y", "categorical_mask"):
        assert torch.equal(getattr(batch_a, name), getattr(batch_b, name)), name


def _sample_one_batch(*, data_generation_seed: int, device: str):
    _set_data_generation_seed(data_generation_seed)
    get_batch = ClassCoverageBatchGenerator.create_prior_get_batch(
        num_classes=3,
        num_features=4,
        prior_type="mlp",
        device=device,
        force_max_num_classes=True,
    )
    return get_batch(
        batch_size=1,
        seq_len=48,
        num_features=4,
        single_eval_pos=40,
        n_targets_per_input=1,
    )


def _make_prior_generator(*, data_generation_seed: int, device: str):
    return ClassCoverageBatchGenerator(
        num_batches=2,
        largest_seqlen=40,
        smallest_seqlen=8,
        num_features=4,
        num_classes=3,
        number_of_test_samples=16,
        prior_type="mlp",
        prior_device=device,
        force_max_num_classes=True,
        data_generation_seed=data_generation_seed,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_prior_generation_depends_only_on_the_seed(device: str):
    batch_a, batch_b, other = (
        _sample_one_batch(data_generation_seed=seed, device=device) for seed in (42, 42, 43)
    )
    _assert_same_batch(batch_a, batch_b)
    assert not torch.equal(batch_a.x, other.x)


@pytest.mark.parametrize("device", DEVICES)
def test_prior_generator_is_deterministic_despite_rng_noise(device: str):
    generator_a = _make_prior_generator(data_generation_seed=42, device=device)
    batches_a = [generator_a.sample_one()[0] for _ in range(2)]

    generator_b = _make_prior_generator(data_generation_seed=42, device=device)
    for batch_a in batches_a:
        random.random()
        np.random.rand()
        torch.rand(128, device=device)
        _assert_same_batch(batch_a, generator_b.sample_one()[0])

    assert not torch.equal(batches_a[0].x, batches_a[1].x)
