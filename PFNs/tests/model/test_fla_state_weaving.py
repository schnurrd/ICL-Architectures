from __future__ import annotations

import torch

from tests.model.fla_test_utils import build_fla_backbone, fla_hidden_size, requires_cuda


@requires_cuda
def test_state_weaving_passes_the_state_to_the_next_layer() -> None:
    torch.manual_seed(0)
    backbone = build_fla_backbone("deltanet", state_weaving=True).cuda()
    initial_states = []

    def record(module, args, kwargs):
        initial_states.append(kwargs["past_key_values"].layers[1].state["recurrent_state"].clone())

    backbone.layers[1].register_forward_pre_hook(record, with_kwargs=True)
    with torch.no_grad():
        _, state = backbone.incontext_fit(torch.randn(2, 5, fla_hidden_size("deltanet"), device="cuda"))

    previous = state["cache_params"].layers[0].state["recurrent_state"]
    torch.testing.assert_close(initial_states[0], previous + backbone.state_weaving_initial_states[1])
