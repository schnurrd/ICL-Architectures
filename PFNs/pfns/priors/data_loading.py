import inspect
import os
import random

from functools import partial
from typing import Callable, Iterator

import numpy as np
import torch
from pfns.batch_shape_sampler import BatchShape
from pfns.priors.prior import Batch
from pfns.utils import set_locals_in_self
from torch.utils.data import DataLoader, IterableDataset
from typing_extensions import override


def worker_init_fn(worker_id: int, epoch: int, seed_offset: int = 0):
    # make sure each worker does not multi-thread
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed = (seed_offset + worker_id + epoch * 10000) % (2**32)

    torch.manual_seed(seed)
    # No need to seed cuda in worker_init_fn if data loading is CPU-only
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)  # Also seed Python's random module if used

    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset
    dataset.epoch_count = epoch


class _BatchedIterableDataset(IterableDataset[Batch]):
    def __init__(
        self,
        get_batch_method: Callable[[], Batch],
        num_steps: int,
        batch_shape_sampler_function: Callable[[int, int], BatchShape],
        **get_batch_kwargs,
    ) -> None:
        super().__init__()
        self.get_batch_method = get_batch_method
        self.pass_batch_index = "batch_index" in inspect.signature(get_batch_method).parameters
        self.num_steps = num_steps
        self.batch_shape_sampler_function = batch_shape_sampler_function
        self.kwargs = get_batch_kwargs
        self.epoch_count = 1

    @override
    def __iter__(self) -> Iterator[Batch]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1

        # Partition the actual steps, including a partial final round of workers.
        for step in range(worker_id, self.num_steps, num_workers):
            batch_shape = self.batch_shape_sampler_function(
                epoch=self.epoch_count,
                step=step,
            )

            # Prepare kwargs for the actual batch fetching method
            kwargs = batch_shape.as_get_batch_kwargs()
            if self.pass_batch_index:
                kwargs["batch_index"] = (self.epoch_count - 1) * self.num_steps + step
            kwargs.update(self.kwargs)

            b = self.get_batch_method(**kwargs)

            assert (
                len(b.x) == len(b.y) == len(b.target_y) == batch_shape.batch_size
            ), "Our code was updated to use the more intuitive batch first format, please make sure your get_batch function returns data with shapes (batch_size, seq_len, ...)"

            # Ensure single_eval_pos is set on the batch object if get_batch_method doesn't handle it
            if b.single_eval_pos is None:
                b.single_eval_pos = batch_shape.single_eval_pos
            b.optimizer_step_progress = batch_shape.optimizer_step_progress
            b.step = step + 10000 * self.epoch_count
            yield b
        self.epoch_count += 1


class StandardDataLoader(DataLoader):
    # Caution, you might need to set self.num_features manually if it is not part of the args.
    def __init__(
        self,
        get_batch_method,
        num_steps,
        batch_shape_sampler_function: Callable[[int, int], BatchShape],
        num_workers=4,
        persistent_workers=False,  # can't update epoch_count from the outside if True and num_workers > 0
        **get_batch_kwargs,
    ):
        set_locals_in_self(locals())

        self.epoch_count = 0
        self.worker_seed_offset = 0
        self.importance_sampling_infos = None

        # Pass sampler and all kwargs to the dataset
        super().__init__(
            dataset=_BatchedIterableDataset(
                get_batch_method,
                num_steps,
                batch_shape_sampler_function=batch_shape_sampler_function,
                **get_batch_kwargs,
            ),
            batch_size=None,  # Batching is handled by the dataset iterator
            batch_sampler=None,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=None,  # Dataset yields complete batches
            persistent_workers=persistent_workers and num_workers > 0,
        )

    def __len__(self):
        return self.num_steps

    def __iter__(self):
        assert hasattr(
            self, "model"
        ), "Please assign model with `dl.model = ...` before training."
        self.epoch_count += 1
        if self.num_workers == 0:
            self.dataset.epoch_count = self.epoch_count
        else:
            self.worker_init_fn = partial(
                worker_init_fn, epoch=self.epoch_count, seed_offset=self.worker_seed_offset
            )
        return super().__iter__()
