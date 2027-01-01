import torch

from pfns.model.criterions import CrossEntropyConfig
from pfns.model.model_config import ModelConfig


def test_query_labels_are_hidden_from_the_model():
    torch.manual_seed(0)
    model = ModelConfig(criterion=CrossEntropyConfig(num_classes=3), emsize=8, nhid=16, nlayers=1, nhead=2).create_model()
    for parameter in model.parameters():  # the attention output is zero at init
        parameter.data.add_(0.1 * torch.randn_like(parameter))
    x, y = torch.randn(2, 8, 4), torch.zeros(2, 8)
    other = y.clone()
    other[:, 5:] = 1
    assert torch.equal(model(x=x, y=y, single_eval_pos=5), model(x=x, y=other, single_eval_pos=5))
