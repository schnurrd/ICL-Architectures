import importlib
from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import partial
from typing import Callable, ClassVar, Optional, Set

import torch

from pfns.base_config import BaseConfig


class PriorConfig(BaseConfig, metaclass=ABCMeta):
    @abstractmethod
    def create_get_batch_method(self) -> Callable:
        pass


@dataclass(frozen=True)
class AdhocPriorConfig(PriorConfig):
    # Set as a class variable instead of being set at init
    prior_names: str | Sequence[str] | None = None
    get_batch_methods: Callable | Sequence[Callable] | None = None
    prior_kwargs: dict | None = None

    strict_field_types: ClassVar[bool] = False

    def create_get_batch_method(self) -> Callable:
        # Local import to avoid circular import
        from pfns.priors import get_batch_sequence

        assert (
            (self.prior_names is None) != (self.get_batch_methods is None)
        ), f"Either prior_name or get_batch_method must be provided, got prior_names={self.prior_names} and get_batch_methods={self.get_batch_methods}"

        if self.prior_names is not None:
            if isinstance(self.prior_names, str): # string is also a sequence
                prior_names = [self.prior_names]
            elif isinstance(self.prior_names, Sequence):
                prior_names = list(self.prior_names)
            else:
                prior_names = [self.prior_names]
            get_batch_methods = []
            for prior_name in prior_names:
                prior_module = importlib.import_module(f"pfns.priors.{prior_name}")
                get_batch_methods.append(prior_module.get_batch)
        else:
            get_batch_methods = (
                self.get_batch_methods
                if isinstance(self.get_batch_methods, Sequence)
                else [self.get_batch_methods]
            )

        return partial(get_batch_sequence(*get_batch_methods), **(self.prior_kwargs or {}))


@dataclass
class Batch:
    """
    A batch of data, with non-optional x, y, and target_y attributes.
    All other attributes are optional.

    If you want to add an attribute for testing only, you can just assign it after creation like:
    ```
        batch = Batch(x=x, y=y, target_y=target_y)
        batch.test_attribute = test_attribute
    ```
    """

    # Required entries
    x: torch.Tensor
    y: torch.Tensor
    target_y: torch.Tensor

    # Optional Batch Entries
    style: Optional[torch.Tensor] = None
    y_style: Optional[torch.Tensor] = None
    style_hyperparameter_values: Optional[torch.Tensor] = None
    single_eval_pos: Optional[torch.Tensor] = None
    causal_model_dag: Optional[object] = None
    mean_prediction: Optional[bool] = (
        None  # this controls whether to do mean prediction in bar_distribution for nonmyopic BO
    )
    info_used_with_gradient_magnitudes: Optional[dict] = None
    gradient_multipliers: Optional[torch.Tensor] = None
    categorical_mask: Optional[torch.Tensor] = None  # Boolean mask [batch_size, num_features] indicating categorical features

    def other_filled_attributes(
        self, set_of_attributes: Set[str] = frozenset(("x", "y", "target_y"))
    ):
        return [
            f.name
            for f in fields(self)
            if f.name not in set_of_attributes and getattr(self, f.name) is not None
        ]
