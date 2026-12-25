import pytest
import torch

pytest.importorskip("fla")

from tests.model.fla_test_utils import (
    build_fla_backbone,
    fla_hidden_size,
    requires_cuda,
)

BIDIRECTIONAL_FLA_MODEL_TYPES = ("linear_attn", "gla", "deltanet")


@pytest.mark.parametrize("model_type", BIDIRECTIONAL_FLA_MODEL_TYPES)
@requires_cuda
def test_bidirectional_reversed_train_tokens_reverse_the_output(model_type: str) -> None:
    """Both directions share their weights and are averaged, so the order must not matter."""
    torch.manual_seed(1)
    train_x = torch.randn(2, 5, fla_hidden_size(model_type), device="cuda")

    def is_reversible(bidirectional: bool) -> bool:
        torch.manual_seed(0)
        backbone = build_fla_backbone(model_type, bidirectional=bidirectional).cuda()
        with torch.no_grad():
            out, _ = backbone.incontext_fit(train_x)
            reversed_out, _ = backbone.incontext_fit(train_x.flip(1))
        return torch.allclose(reversed_out.flip(1), out, rtol=1e-5, atol=1e-5)

    assert is_reversible(bidirectional=True)
    assert not is_reversible(bidirectional=False)


@pytest.mark.parametrize("model_type", BIDIRECTIONAL_FLA_MODEL_TYPES)
@requires_cuda
def test_bidirectional_test_tokens_are_independent(model_type: str) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    backbone = build_fla_backbone(model_type, bidirectional=True).to(device)
    embed_dim = fla_hidden_size(model_type)
    train_x = torch.randn(2, 4, embed_dim, device=device)
    test_x = torch.randn(2, 3, embed_dim, device=device)
    perturbed_test_x = test_x.clone()
    perturbed_test_x[:, 0, :] += 10.0

    with torch.no_grad():
        _, state = backbone.incontext_fit(train_x)
        out = backbone.incontext_predict(test_x, state)
        out_perturbed = backbone.incontext_predict(perturbed_test_x, state)

    torch.testing.assert_close(out[:, 1:, :], out_perturbed[:, 1:, :], rtol=1e-5, atol=1e-5)
