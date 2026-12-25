import importlib
from contextlib import ExitStack

import pytest
import torch

pytest.importorskip("fla")
from fla.modules.l2norm import l2norm

from tests.model.fla_test_utils import (
    FLA_MODEL_TYPES,
    build_fla_backbone,
    fla_hidden_size,
    requires_cuda,
)


def test_deltanet_beta_decay_tokens_per_step_shares_steps():
    from pfns.model.fla_patches import _apply_deltanet_beta_decay

    beta = torch.ones(1, 6, 2)

    paired = _apply_deltanet_beta_decay(beta, mode="online_inverse", t0=2, tokens_per_step=2)
    expected = torch.tensor([1.0, 1.0, 2 / 3, 2 / 3, 0.5, 0.5]).view(1, 6, 1)
    torch.testing.assert_close(paired, expected.expand_as(beta))

    offset = _apply_deltanet_beta_decay(
        beta, mode="online_inverse", t0=2, start_position=3, tokens_per_step=2
    )
    expected_offset = torch.tensor([2 / 5, 2 / 5, 2 / 6, 2 / 6, 2 / 7, 2 / 7]).view(1, 6, 1)
    torch.testing.assert_close(offset, expected_offset.expand_as(beta))

    with pytest.raises(ValueError, match="tokens_per_step must be >= 1"):
        _apply_deltanet_beta_decay(beta, mode="online_inverse", t0=2, tokens_per_step=0)


@pytest.mark.parametrize("tokens_per_step", [1, 2])
@requires_cuda
def test_deltanet_beta_decay_cached_test_paths_agree(tokens_per_step: int):
    """The parallel and sequential cached test paths use the same decay schedule."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    backbone = build_fla_backbone(
        "deltanet",
        deltanet_beta_decay="online_inverse",
        deltanet_beta_decay_t0=1,
        deltanet_beta_decay_tokens_per_step=tokens_per_step,
    ).to(device)
    embed_dim = fla_hidden_size("deltanet")
    train_x = torch.randn(2, 2, embed_dim, device=device)
    test_x = torch.randn(2, 5, embed_dim, device=device)

    with torch.no_grad():
        _, cache = backbone._run_fla(train_x)
        assert backbone._beta_decay_steps_in_cache(
            backbone._cache_seq_length(cache)
        ) == 2 // tokens_per_step
        parallel = backbone._run_test_with_cache(test_x, cache)
        _, cache = backbone._run_fla(train_x)
        sequential = backbone._run_test_with_cache_naive(
            test_x, cache, use_custom_recurrent=True, use_custom_shortconv=True
        )

    torch.testing.assert_close(parallel, sequential, rtol=1e-6, atol=1e-6)


@requires_cuda
def test_deltanet_beta_decay_patch_matches_manual_decayed_beta():
    import fla.layers.delta_net as deltanet_layer
    from pfns.model.fla_patches import (
        _apply_deltanet_beta_decay,
        _maybe_patch_deltanet_with_stateless_recurrent,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    inputs = {
        "q": torch.randn(2, 5, 3, 4, device=device, dtype=torch.float32),
        "k": torch.randn(2, 5, 3, 4, device=device, dtype=torch.float32),
        "v": torch.randn(2, 5, 3, 6, device=device, dtype=torch.float32),
        "beta": torch.rand(2, 5, 3, device=device, dtype=torch.float32),
        "initial_state": torch.randn(2, 3, 4, 6, device=device, dtype=torch.float32),
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    manual_inputs = {
        **inputs,
        "beta": _apply_deltanet_beta_decay(
            inputs["beta"],
            mode="online_inverse",
            t0=2,
        ),
    }
    expected_out, expected_state = deltanet_layer.fused_recurrent_delta_rule(
        **manual_inputs,
    )

    with _maybe_patch_deltanet_with_stateless_recurrent(
        False,
        beta_decay="online_inverse",
        beta_decay_t0=2,
    ):
        actual_out, actual_state = deltanet_layer.fused_recurrent_delta_rule(**inputs)

    torch.testing.assert_close(actual_out, expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "layer_name, kernel_name",
    [
        ("linear_attn", "fused_recurrent_linear_attn"),
        ("linear_attn", "chunk_linear_attn"),
        ("linear_attn", "fused_chunk_linear_attn"),
        ("gla", "fused_recurrent_gla"),
        ("gla", "chunk_gla"),
        ("gla", "fused_chunk_gla"),
        ("delta_net", "fused_recurrent_delta_rule"),
        ("delta_net", "chunk_delta_rule"),
        ("gated_deltanet", "fused_recurrent_gated_delta_rule"),
        ("gated_deltanet", "chunk_gated_delta_rule"),
    ],
)
@requires_cuda
def test_final_state_readout_kernels_read_native_final_state(layer_name: str, kernel_name: str):
    from pfns.model import fla_patches

    torch.manual_seed(0)
    layer = importlib.import_module(f"fla.layers.{layer_name}")
    patch_name = layer_name.replace("delta_net", "deltanet")
    patch = getattr(fla_patches, f"_maybe_patch_{patch_name}_with_stateless_recurrent")
    # The DeltaNet chunk kernel requires bf16.
    dtype = torch.bfloat16 if kernel_name == "chunk_delta_rule" else torch.float32

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    inputs = {
        "q": rand(2, 80, 3, 4),
        "k": rand(2, 80, 3, 4),
        "v": rand(2, 80, 3, 6),
        "initial_state": rand(2, 3, 4, 6),
        "output_final_state": True,
    }
    if layer_name == "linear_attn":
        inputs["normalize"] = False
    elif layer_name == "gla":
        inputs["gk"] = torch.nn.functional.logsigmoid(rand(2, 80, 3, 4))
    else:
        inputs.update(beta=rand(2, 80, 3).sigmoid(), use_qk_l2norm_in_kernel=True)
        if layer_name == "gated_deltanet":
            inputs["g"] = torch.nn.functional.logsigmoid(rand(2, 80, 3))

    # The patched linear attention and GLA chunk kernels run the recurrent kernel.
    native_name = kernel_name if "delta" in layer_name else f"fused_recurrent_{layer_name}"
    native_out, native_state = getattr(layer, native_name)(**inputs)
    q = inputs["q"].float()
    q = l2norm(q) if "delta" in layer_name else q
    expected = torch.einsum("bthd,bhdm->bthm", q * 4**-0.5, native_state.float()).to(dtype)
    assert not torch.allclose(native_out, expected, rtol=1e-2, atol=1e-2)

    if kernel_name.endswith("chunk_gla"):
        inputs["g"] = inputs.pop("gk")
    with patch(False, final_state_readout=True):
        out, state = getattr(layer, kernel_name)(**inputs)

    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(state, native_state, rtol=1e-3, atol=1e-3)


@requires_cuda
def test_final_state_readout_eval_test_tokens_are_independent():
    torch.manual_seed(0)
    backbone = build_fla_backbone(
        "linear_attn",
        sequence_mode="Comb_MT",
        final_state_readout=True,
    ).to("cuda")
    backbone.eval()

    x = torch.randn(2, 6, 1, fla_hidden_size("linear_attn"), device="cuda")
    x_perturbed = x.clone()
    x_perturbed[:, 5] += 10.0

    with torch.no_grad():
        out = backbone(x, single_eval_pos=3)
        out_perturbed = backbone(x_perturbed, single_eval_pos=3)

    torch.testing.assert_close(out[:, 3:5], out_perturbed[:, 3:5])
    assert not torch.allclose(out[:, 5], out_perturbed[:, 5])


@pytest.mark.parametrize("model_type", ["gla", "gated_deltanet"])
def test_final_state_readout_cached_stateless_path_skips_query_decay(model_type: str):
    torch.manual_seed(0)
    backbone = build_fla_backbone(model_type, final_state_readout=True)

    batch_size = 2
    seq_len = 1
    num_heads = 3
    key_dim = 4
    value_dim = 6
    q = torch.randn(batch_size, seq_len, num_heads, key_dim)
    k = torch.randn(batch_size, seq_len, num_heads, key_dim)
    v = torch.randn(batch_size, seq_len, num_heads, value_dim)
    initial_state = torch.randn(batch_size, num_heads, key_dim, value_dim)
    scale = 0.5

    with ExitStack() as stack:
        for ctx in backbone._patch_contexts(use_custom_recurrent=True):
            stack.enter_context(ctx)
        if model_type == "gla":
            import fla.layers.gla as gla_layer

            g = torch.randn(batch_size, seq_len, num_heads, key_dim).clamp(-2.0, 2.0)
            out, _ = gla_layer.fused_recurrent_gla(
                q=q,
                k=k,
                v=v,
                gk=g,
                scale=scale,
                initial_state=initial_state,
            )
            q_read = q * scale
            q_decayed = q_read * g.exp()
        elif model_type == "gated_deltanet":
            import fla.layers.gated_deltanet as gated_deltanet_layer

            g = torch.randn(batch_size, seq_len, num_heads).clamp(-2.0, 2.0)
            out, _ = gated_deltanet_layer.fused_recurrent_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=torch.rand(batch_size, seq_len, num_heads),
                scale=scale,
                initial_state=initial_state,
                use_qk_l2norm_in_kernel=False,
            )
            q_read = q * scale
            q_decayed = q_read * g.exp().unsqueeze(-1)
        else:
            raise AssertionError(f"Unhandled model_type={model_type}")

    expected = torch.einsum("bthd,bhdm->bthm", q_read, initial_state)
    decayed = torch.einsum("bthd,bhdm->bthm", q_decayed, initial_state)

    torch.testing.assert_close(out, expected)
    assert not torch.allclose(out, decayed)


def _matching_backbones(model_type, *, chunk_size=None):
    reference = build_fla_backbone(model_type, train=True)
    candidate = build_fla_backbone(model_type, train=True, cache_chunk_size=chunk_size)
    candidate.load_state_dict(reference.state_dict())
    return reference.cuda(), candidate.cuda()


def _split_inputs(model_type, train_len, test_len):
    x = torch.randn(2, train_len + test_len, fla_hidden_size(model_type), device="cuda")
    return x[:, :train_len], x[:, train_len:]


DECAY = {"deltanet_beta_decay": "online_inverse", "deltanet_beta_decay_t0": 4}


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [
        *((model_type, {}) for model_type in FLA_MODEL_TYPES),
        ("deltanet", DECAY),
        ("deltanet", {**DECAY, "deltanet_beta_decay_tokens_per_step": 2}),
    ],
)
@requires_cuda
def test_cached_prediction_matches_a_forward_pass_per_test_token(model_type: str, kwargs: dict):
    """Predictions and gradients with the cache match a native pass over the context and one test token."""
    torch.manual_seed(0)
    backbone = build_fla_backbone(model_type, train=True, **kwargs).cuda()
    with torch.no_grad():
        for parameter in backbone.parameters():  # the recurrent part is tiny at init
            parameter.add_(0.1 * torch.randn_like(parameter))
    # With decay, test token i uses decay step train_len + i, so only the first one is comparable.
    train_x, test_x = _split_inputs(model_type, train_len=12, test_len=1 if kwargs else 8)
    inputs = [train_x.requires_grad_(), test_x.requires_grad_(), *backbone.parameters()]
    weights = torch.randn_like(test_x)

    tokens = test_x.split(1, dim=1)
    expected = torch.cat([backbone._run_fla(torch.cat([train_x, x], dim=1))[0][:, -1:] for x in tokens], dim=1)
    expected_grads = torch.autograd.grad((expected * weights).sum(), inputs, allow_unused=True)
    _, cache = backbone._run_fla(train_x)
    actual = backbone._run_test_with_cache(test_x, cache)
    grads = torch.autograd.grad((actual * weights).sum(), inputs, allow_unused=True)

    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        if expected_grad is None:  # the token embedding is unused
            assert grad is None
        else:
            torch.testing.assert_close(grad, expected_grad, rtol=0, atol=5e-3 * float(expected_grad.abs().max()))


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_fla_cache_chunking_matches_gradients(model_type: str):
    torch.manual_seed(0)
    backbone_full, backbone_chunked = _matching_backbones(model_type, chunk_size=4)
    train_x_base, test_x_base = _split_inputs(model_type, train_len=10, test_len=10)

    train_x_full = train_x_base.clone().requires_grad_(True)
    test_x_full = test_x_base.clone().requires_grad_(True)
    _, past_full = backbone_full._run_fla(train_x_full)
    assert past_full is not None
    out_full = backbone_full._run_test_with_cache(
        test_x_full,
        past_full,
        use_custom_recurrent=False,
        use_custom_shortconv=False,
    )
    out_full.sum().backward()

    train_x_chunked = train_x_base.clone().requires_grad_(True)
    test_x_chunked = test_x_base.clone().requires_grad_(True)
    _, past_chunked = backbone_chunked._run_fla(train_x_chunked)
    assert past_chunked is not None
    out_chunked = backbone_chunked._run_test_with_cache(
        test_x_chunked,
        past_chunked,
        use_custom_recurrent=False,
        use_custom_shortconv=False,
    )
    out_chunked.sum().backward()

    torch.testing.assert_close(train_x_chunked.grad, train_x_full.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(test_x_chunked.grad, test_x_full.grad, rtol=1e-4, atol=1e-4)
    
    for (name_full, param_full), (name_chunked, param_chunked) in zip(
        backbone_full.named_parameters(), backbone_chunked.named_parameters()
    ):
        assert name_full == name_chunked
        if param_full.grad is None or param_chunked.grad is None:
            assert param_full.grad is None and param_chunked.grad is None
            continue
        torch.testing.assert_close(param_chunked.grad, param_full.grad, rtol=1e-4, atol=1e-4)
