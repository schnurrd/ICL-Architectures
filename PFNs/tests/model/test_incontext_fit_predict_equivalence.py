import pytest
import torch

from pfns.model.backbones import (
    LinearAttentionBackboneConfig,
    TransformerBackboneConfig,
    TwoAxisBackboneConfig,
)
from pfns.model.tabular_model import TabularModel
from tests.model.fla_test_utils import (
    FLA_MODEL_TYPES,
    build_fla_backbone,
    fla_hidden_size,
    fla_tolerances,
    requires_cuda,
)


def _assert_fit_predict_matches_forward(
    backbone, *, ninp: int, attention_between_features: bool, device: str, rtol: float = 1e-5, atol: float = 1e-5
) -> None:
    num_features, train_len = 4, 7
    model = TabularModel(
        transformer_layers=backbone,
        ninp=ninp,
        nhid=64,
        attention_between_features=attention_between_features,
        features_per_group=1 if attention_between_features else num_features,
        batch_first=True,
    ).to(device).eval()
    train_x = torch.randn(2, train_len, num_features, device=device)
    train_y = torch.randn(2, train_len, 1, device=device)
    test_x = torch.randn(2, 4, num_features, device=device)

    with torch.no_grad():
        for parameter in model.parameters():  # the attention output is zero at init
            parameter.add_(0.1 * torch.randn_like(parameter))
        expected = model(x=train_x, y=train_y, test_x=test_x, single_eval_pos=train_len)
        state = model.incontext_fit(x=train_x, y=train_y)
        actual = model.incontext_predict(state, test_x=test_x)

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _transformer(**layer_kwargs):
    return TransformerBackboneConfig(nhead=2, nhid=64, nlayers=2, layer_kwargs=layer_kwargs)


def _linear_attention(**layer_kwargs):
    return LinearAttentionBackboneConfig(
        nlayers=2, nhead=2, mlp_hidden_dim=64, layer_kwargs={"norm_type": "layernorm", **layer_kwargs}
    )


def _two_axis(row_attention):
    return TwoAxisBackboneConfig(nlayers=2, nhead=2, dim_feedforward=64, row_attention=row_attention)


@pytest.mark.parametrize(
    "config, attention_between_features",
    [
        pytest.param(_transformer(), True, id="transformer"),
        pytest.param(_transformer(item_attention_use_rope=True), True, id="transformer_rope"),
        pytest.param(_linear_attention(), False, id="linear_attention"),
        pytest.param(_linear_attention(causal=True), False, id="linear_attention_causal"),
        pytest.param(_linear_attention(causal_train_only=True), False, id="linear_attention_causal_train_only"),
        pytest.param(_two_axis("deltanet"), True, id="two_axis_deltanet"),
        pytest.param(_two_axis("linear"), True, id="two_axis_linear"),
    ],
)
def test_incontext_fit_predict_matches_forward_non_fla(config, attention_between_features: bool) -> None:
    torch.manual_seed(0)
    backbone = config.create_backbone(ninp=32, attention_between_features=attention_between_features)
    _assert_fit_predict_matches_forward(
        backbone, ninp=32, attention_between_features=attention_between_features, device="cpu"
    )


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_incontext_fit_predict_matches_forward_fla(model_type: str) -> None:
    torch.manual_seed(0)
    rtol, atol = fla_tolerances(model_type, default=(1e-5, 1e-5))
    _assert_fit_predict_matches_forward(
        build_fla_backbone(model_type, size="equivalence"),
        ninp=fla_hidden_size(model_type, size="equivalence"),
        attention_between_features=False,
        device="cuda",
        rtol=rtol,
        atol=atol,
    )
