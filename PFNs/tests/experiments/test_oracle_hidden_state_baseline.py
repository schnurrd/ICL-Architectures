import pytest
import torch

pytest.importorskip("fla")

from pfns.experiments.model_benchmarks.oracle_hidden_state_baseline import (
    OracleHiddenStateBaseline,
    OracleHiddenStateConfig,
)
from pfns.model.tabular_model import TabularModel
from tests.model.fla_test_utils import build_fla_backbone, fla_hidden_size, requires_cuda


def _build_oracle(**config) -> OracleHiddenStateBaseline:
    torch.manual_seed(0)
    model = TabularModel(
        transformer_layers=build_fla_backbone("deltanet"),
        ninp=fla_hidden_size("deltanet"),
        nhid=32,
        attention_between_features=False,
        features_per_group=4,
        batch_first=True,
    )
    model.criterion = torch.nn.MSELoss(reduction="none")
    config = OracleHiddenStateConfig(lr=0.1, tolerance=0.0, query_batch_size=2, **config)
    return OracleHiddenStateBaseline(base_model=model, optimization_config=config).cuda()


@requires_cuda
def test_oracle_hidden_state_baseline_reduces_train_loss():
    oracle = _build_oracle(num_epochs=20, patience=8)
    x, y = torch.randn(1, 4, 4, device="cuda"), torch.randn(1, 4, 1, device="cuda")

    def loss(state):
        with torch.no_grad():
            return torch.nn.functional.mse_loss(oracle.incontext_predict(state, test_x=x), y).item()

    assert loss(oracle.incontext_fit(x, y)) < 0.97 * loss(oracle.base_model.incontext_fit(x, y))
