"""Prior that reads the datasets written by `run_prior_generation_cli.py`."""

import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import torch
from torch.nn.utils.rnn import pad_sequence

from pfns.priors.prior import Batch, PriorConfig


@dataclass(frozen=True)
class PregeneratedPriorConfig(PriorConfig):
    """
    Reads the datasets in their stored order, so that every model sees the same batches and no
    dataset is repeated. Needs a constant batch size that divides the number of datasets per shard.
    """

    data_dir: str

    def create_get_batch_method(self) -> Callable[..., Batch]:
        data_dir = Path(self.data_dir)
        settings = json.loads((data_dir / "settings.json").read_text())
        return partial(read_batch, data_dir, settings["datasets_per_shard"])


def read_batch(
    data_dir: Path, datasets_per_shard: int, *, batch_index: int, batch_size: int, seq_len: int, **kwargs
) -> Batch:
    shard_index, first = divmod(batch_index * batch_size, datasets_per_shard)
    path = data_dir / f"shard_{shard_index:05d}.pt"
    while not path.exists():
        print(f"Waiting until {path} is generated.", flush=True)
        time.sleep(30)
    shard = torch.load(path, mmap=True)

    y = shard["y"][first : first + batch_size].float()
    assert y.shape == (batch_size, seq_len), f"Expected {(batch_size, seq_len)}, got {tuple(y.shape)}"

    # x has one row per feature, with the features of all datasets below each other.
    x = shard["x"].split(shard["num_features"].tolist())[first : first + batch_size]
    x = pad_sequence(x, batch_first=True).transpose(1, 2).contiguous().float()

    return Batch(x=x, y=y, target_y=y)
