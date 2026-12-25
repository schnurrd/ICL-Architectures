import pytest
import torch

from pfns.priors.associative_recall import get_batch
from tests.model.fla_test_utils import requires_cuda

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def _oracle_accuracy_from_context(batch, single_eval_pos: int) -> float:
    train_x = batch.x[:, :single_eval_pos]
    train_y = batch.y[:, :single_eval_pos].long()
    test_x = batch.x[:, single_eval_pos:]
    test_y = batch.target_y[:, single_eval_pos:].long()

    # Exact lookup oracle: find identical key vectors in the context.
    matches = (test_x[:, :, None, :] == train_x[:, None, :, :]).all(dim=-1)
    assert torch.all(matches.any(dim=-1)), "Each query must match a context key."

    label_matches = train_y[:, None, :] == test_y[:, :, None]
    correct = (matches & label_matches).any(dim=-1)
    return float(correct.float().mean().item())


@pytest.mark.parametrize("device", DEVICES)
def test_get_batch_oracle_has_perfect_accuracy(device: str):
    torch.manual_seed(0)

    single_eval_pos = 32
    batch = get_batch(
        batch_size=8,
        seq_len=48,
        num_features=5,
        single_eval_pos=single_eval_pos,
        max_num_classes=10,
        batch_device=device,
    )

    assert batch.x.shape == (8, 48, 5)
    assert batch.y.shape == (8, 48)
    assert int(batch.single_eval_pos) == single_eval_pos

    oracle_acc = _oracle_accuracy_from_context(batch, single_eval_pos=single_eval_pos)
    assert oracle_acc == 1.0
