#!/usr/bin/env python3
"""Generate classification datasets from the TabICLv2 prior for `PregeneratedPriorConfig`."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from tabicl.prior import PriorDataset
from tabicl.prior.graph_lib._config import PriorConfig
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-datasets", type=int, default=6_400_000, help="Rounded up to full shards")
    parser.add_argument("--datasets-per-shard", type=int, default=1024, help="Multiple of the training batch size")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(), help="Processes, each needs about 1 GB RAM")
    return parser.parse_args()


def generate_shard(shard_index: int, *, output_dir: Path, datasets_per_shard: int, seed: int) -> None:
    path = output_dir / f"shard_{shard_index:05d}.pt"
    if path.exists():
        return

    # tabicl draws from the global random states. Its own worker pool would copy them to every worker
    # and repeat the draws, so each shard is generated in one process with its own seed.
    numpy_seed, torch_seed = np.random.SeedSequence([seed, shard_index]).generate_state(2)
    np.random.seed(numpy_seed)
    torch.manual_seed(int(torch_seed))

    # Settings of TabICL's scripts/train_v2_clf_stage1.sh, but with the 1000 rows of our main models.
    prior = PriorDataset(
        batch_size=1,
        min_features=1,
        max_features=100,
        max_classes=10,
        max_seq_len=1000,
        min_train_size=0.3,
        max_train_size=0.9,
        prior_type="graph_scm",
        config=PriorConfig(filter_unpredictable_graphs=True, filter_unpredictable_datasets=True),
        n_jobs=1,
    )

    x, y, num_features = [], [], []
    for _ in range(datasets_per_shard):
        batch_x, batch_y, batch_num_features, _, _ = prior.get_batch()
        num_features.append(int(batch_num_features[0]))
        x.append(batch_x[0, :, : num_features[-1]].T.half())
        y.append(batch_y[0].to(torch.uint8))

    shard = {"x": torch.cat(x), "y": torch.stack(y), "num_features": torch.tensor(num_features)}
    temporary_path = path.with_suffix(".tmp")
    torch.save(shard, temporary_path)
    temporary_path.rename(path)


def main() -> None:
    args = parse_args()
    settings = {"datasets_per_shard": args.datasets_per_shard, "seed": args.seed}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings_path = args.output_dir / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError(f"{args.output_dir} contains datasets with other settings.")
    settings_path.write_text(json.dumps(settings, indent=2))

    num_shards = -(-args.num_datasets // args.datasets_per_shard)
    generate = partial(generate_shard, output_dir=args.output_dir, **settings)
    # tabicl iterates over sets of strings, whose order depends on the hash seed of a new process.
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(args.num_workers, mp_context=get_context("spawn")) as pool:
        for _ in tqdm(pool.map(generate, range(num_shards)), total=num_shards, unit="shard"):
            pass


if __name__ == "__main__":
    main()
