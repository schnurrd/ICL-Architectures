from __future__ import annotations


import pytest
import torch

from tests.model.fla_test_utils import (
    FLA_MODEL_TYPES,
    build_fla_backbone,
    fla_hidden_size,
    requires_cuda,
)


STATE_PASSING_MODEL_TYPES = tuple(
    model_type for model_type in FLA_MODEL_TYPES if model_type != "mamba2"
)


def _assert_same_tensors(left: object, right: object) -> None:
    if torch.is_tensor(left):
        assert torch.is_tensor(right)
        torch.testing.assert_close(left, right)
        return
    if isinstance(left, dict):
        assert isinstance(right, dict)
        left_keys = {key for key in left if not str(key).startswith("_")}
        right_keys = {key for key in right if not str(key).startswith("_")}
        assert left_keys == right_keys
        for key in left_keys:
            _assert_same_tensors(left[key], right[key])
        return
    if isinstance(left, (list, tuple)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right):
            _assert_same_tensors(left_item, right_item)
        return
    if hasattr(left, "__dict__"):
        assert hasattr(right, "__dict__")
        _assert_same_tensors(vars(left), vars(right))
        return
    assert left == right


@pytest.mark.parametrize("model_type", STATE_PASSING_MODEL_TYPES)
@requires_cuda
def test_state_passing_remembers_train_cache(model_type: str) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    backbone = build_fla_backbone(
        model_type,
        sequence_mode="Comb_ST",
        state_passing=True,
        state_passing_dropout=0.0,
        train=True,
    ).to(device)

    batch_size = 2
    seq_len = 8
    train_len = 5
    embed_dim = fla_hidden_size(model_type)
    x = torch.randn(batch_size, seq_len, 1, embed_dim, device=device)
    x_batched = x.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
    train_x = x_batched[:, :train_len]
    with torch.no_grad():
        assert backbone.state_passing is not None
        backbone.state_passing.reset()
        _ = backbone(x, single_eval_pos=train_len)
        remembered_cache = backbone.state_passing.previous_cache

        _, state = backbone.incontext_fit(train_x)
        expected_cache = state["cache_params"]

    _assert_same_tensors(remembered_cache, expected_cache)
