from contextlib import ExitStack

import pytest
import torch

pytest.importorskip("fla")
from fla.layers.gla import fused_recurrent_gla
from fla.layers.linear_attn import fused_recurrent_linear_attn
from fla.modules.l2norm import l2norm

from tests.model.fla_test_utils import (
    fla_cache_equivalence_tolerances,
    FLA_MODEL_TYPES,
    build_fla_backbone,
    fla_model_config_kwargs,
    fla_hidden_size,
    fla_tolerances,
    requires_cuda,
)


def _run_repeated_cache_reference(
    backbone,
    test_x: torch.Tensor,
    past,
    *,
    use_custom_recurrent: bool,
    use_custom_shortconv: bool,
) -> torch.Tensor:
    batch_size, test_len, embed_dim = test_x.shape
    repeated_cache = backbone._repeat_cache(past, test_len)
    test_x_flat = test_x.contiguous().view(batch_size * test_len, 1, embed_dim)
    out_ref, _ = backbone._run_fla(
        test_x_flat,
        cache_params=repeated_cache,
        return_cache=False,
        use_custom_recurrent=use_custom_recurrent,
        use_custom_shortconv=use_custom_shortconv,
    )
    return out_ref.view(batch_size, test_len, embed_dim)


def test_fla_output_unpacker_accepts_tuple_outputs():
    from pfns.model.backbones import FLABackbone

    hidden_state = torch.randn(2, 3, 4)
    cache_params = object()

    out, cache = FLABackbone._unpack_fla_output(
        (hidden_state, cache_params),
        return_cache=True,
    )
    assert out is hidden_state
    assert cache is cache_params

    out, cache = FLABackbone._unpack_fla_output(
        (hidden_state,),
        return_cache=False,
    )
    assert out is hidden_state
    assert cache is None


@requires_cuda
def test_fla_linear_attn_matches_gla_without_gating():
    torch.manual_seed(0)
    device = torch.device("cuda")

    batch_size = 2
    seq_len = 7
    num_heads = 3
    key_dim = 8
    value_dim = 6

    q = torch.randn(batch_size, seq_len, num_heads, key_dim, device=device)
    k = torch.randn(batch_size, seq_len, num_heads, key_dim, device=device)
    v = torch.randn(batch_size, seq_len, num_heads, value_dim, device=device)
    initial_state = torch.randn(batch_size, num_heads, key_dim, value_dim, device=device)

    out_linear, final_state_linear = fused_recurrent_linear_attn(
        q,
        k,
        v,
        initial_state=initial_state,
        output_final_state=True,
        normalize=False,
    )

    neutral_gate = torch.zeros(batch_size, seq_len, num_heads, key_dim, device=device)
    out_gla, final_state_gla = fused_recurrent_gla(
        q,
        k,
        v,
        gk=neutral_gate,
        initial_state=initial_state,
        output_final_state=True,
    )

    torch.testing.assert_close(out_linear, out_gla, rtol=0.0, atol=0.0)
    torch.testing.assert_close(final_state_linear, final_state_gla, rtol=0.0, atol=0.0)


def _expected_final_state_readout(
    q: torch.Tensor,
    k: torch.Tensor,
    final_state: torch.Tensor,
    *,
    scale: float | None,
    use_qk_l2norm_in_kernel: bool = False,
) -> torch.Tensor:
    q_read = l2norm(q.float()) if use_qk_l2norm_in_kernel else q.float()
    q_read = q_read * (k.shape[-1] ** -0.5 if scale is None else scale)
    return torch.einsum("bthd,bhdm->bthm", q_read, final_state.float()).to(q.dtype)


def test_deltanet_beta_decay_scales_late_positions():
    from pfns.model.fla_patches import _apply_deltanet_beta_decay

    beta = torch.ones(1, 5, 2)

    unchanged = _apply_deltanet_beta_decay(beta, mode="none", t0=2)
    assert unchanged is beta

    online_inverse = _apply_deltanet_beta_decay(beta, mode="online_inverse", t0=2)
    expected_online = torch.tensor([1.0, 2 / 3, 0.5, 0.4, 2 / 6]).view(1, 5, 1)
    torch.testing.assert_close(online_inverse, expected_online.expand_as(beta))

    offset_online_inverse = _apply_deltanet_beta_decay(
        beta,
        mode="online_inverse",
        t0=2,
        start_position=3,
    )
    expected_offset_online = torch.tensor(
        [2 / 5, 2 / 6, 2 / 7, 0.25, 2 / 9]
    ).view(1, 5, 1)
    torch.testing.assert_close(
        offset_online_inverse,
        expected_offset_online.expand_as(beta),
    )

    tensor_offset_online_inverse = _apply_deltanet_beta_decay(
        beta,
        mode="online_inverse",
        t0=2,
        start_position=torch.arange(5),
    )
    expected_tensor_offset_online = torch.tensor(
        [1.0, 0.5, 2 / 6, 0.25, 0.2]
    ).view(1, 5, 1)
    torch.testing.assert_close(
        tensor_offset_online_inverse,
        expected_tensor_offset_online.expand_as(beta),
    )

    with pytest.raises(ValueError, match="start_position must be >= 0"):
        _apply_deltanet_beta_decay(
            beta,
            mode="online_inverse",
            t0=2,
            start_position=torch.tensor([0, -1]),
        )

    with pytest.raises(ValueError, match="deltanet_beta_decay must be one of"):
        _apply_deltanet_beta_decay(beta, mode="not_a_decay", t0=2)

    with pytest.raises(ValueError, match="deltanet_beta_decay must be one of"):
        _apply_deltanet_beta_decay(beta, mode="online_sqrt_inverse", t0=2)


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


def test_deltanet_beta_decay_tokens_per_step_validates_backbone_config():
    from pfns.model.backbones import FLABackboneConfig

    config_kwargs = fla_model_config_kwargs("deltanet", size="small")
    with pytest.raises(ValueError, match="requires deltanet_beta_decay"):
        FLABackboneConfig(
            model_type="deltanet",
            config_kwargs=config_kwargs,
            deltanet_beta_decay_tokens_per_step=2,
        )
    with pytest.raises(ValueError, match="tokens_per_step must be >= 1"):
        FLABackboneConfig(
            model_type="deltanet",
            config_kwargs=config_kwargs,
            deltanet_beta_decay="online_inverse",
            deltanet_beta_decay_tokens_per_step=0,
        )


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


def test_deltanet_beta_decay_validates_backbone_config():
    from pfns.model.backbones import FLABackboneConfig

    config_kwargs = fla_model_config_kwargs("deltanet", size="small")
    config = FLABackboneConfig(
        model_type="deltanet",
        config_kwargs=config_kwargs,
        deltanet_beta_decay="online_inverse",
        deltanet_beta_decay_t0=2,
    )
    assert config.deltanet_beta_decay == "online_inverse"

    with pytest.raises(ValueError, match="model_type='deltanet'"):
        FLABackboneConfig(
            model_type="gla",
            config_kwargs=fla_model_config_kwargs("gla", size="small"),
            deltanet_beta_decay="online_inverse",
        )

    with pytest.raises(ValueError, match="state_passing"):
        FLABackboneConfig(
            model_type="deltanet",
            config_kwargs=config_kwargs,
            deltanet_beta_decay="online_inverse",
            state_passing=True,
        )


def test_deltanet_beta_decay_patch_accepts_positional_beta():
    from pfns.model.fla_patches import (
        _apply_deltanet_beta_decay,
        _deltanet_beta_decay_patch,
    )

    q = torch.empty(1)
    k = torch.empty(1)
    v = torch.empty(1)
    beta = torch.ones(1, 4, 1)

    def original_kernel(*args, **kwargs):
        return args[3], kwargs.get("initial_state")

    patched_kernel = _deltanet_beta_decay_patch(
        original_kernel,
        mode="online_inverse",
        t0=2,
    )
    actual_beta, actual_state = patched_kernel(q, k, v, beta, initial_state="state")

    expected_beta = _apply_deltanet_beta_decay(beta, mode="online_inverse", t0=2)
    torch.testing.assert_close(actual_beta, expected_beta)
    assert actual_state == "state"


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
    "case",
    ["linear_attn", "gla", "deltanet", "gated_deltanet"],
)
@requires_cuda
def test_final_state_readout_kernels_match_native_final_state_readout(case: str):
    torch.manual_seed(0)

    import fla.layers.delta_net as deltanet_layer
    import fla.layers.gated_deltanet as gated_deltanet_layer
    import fla.layers.gla as gla_layer
    import fla.layers.linear_attn as linear_attn_layer
    from pfns.model.fla_patches import (
        _maybe_patch_deltanet_with_stateless_recurrent,
        _maybe_patch_gated_deltanet_with_stateless_recurrent,
        _maybe_patch_gla_with_stateless_recurrent,
        _maybe_patch_linear_attn_with_stateless_recurrent,
    )

    device = torch.device("cuda")
    base_inputs = {
        "q": torch.randn(2, 5, 3, 4, device=device),
        "k": torch.randn(2, 5, 3, 4, device=device),
        "v": torch.randn(2, 5, 3, 6, device=device),
        "scale": 0.5,
        "initial_state": torch.randn(2, 3, 4, 6, device=device),
        "output_final_state": True,
    }
    use_l2 = False

    if case == "linear_attn":
        inputs = {**base_inputs, "normalize": False}
        original_kernel = linear_attn_layer.fused_recurrent_linear_attn
        patched_kernel = lambda: linear_attn_layer.fused_recurrent_linear_attn
        patch_context = _maybe_patch_linear_attn_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "gla":
        gk = torch.randn(2, 5, 3, 4, device=device).clamp(-2.0, 2.0)
        inputs = {**base_inputs, "gk": gk}
        original_kernel = gla_layer.fused_recurrent_gla
        patched_kernel = lambda: gla_layer.fused_recurrent_gla
        patch_context = _maybe_patch_gla_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "deltanet":
        inputs = {
            **base_inputs,
            "beta": torch.rand(2, 5, 3, device=device),
            "use_qk_l2norm_in_kernel": True,
        }
        use_l2 = True
        original_kernel = deltanet_layer.fused_recurrent_delta_rule
        patched_kernel = lambda: deltanet_layer.fused_recurrent_delta_rule
        patch_context = _maybe_patch_deltanet_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "gated_deltanet":
        g = torch.randn(2, 5, 3, device=device).clamp(-2.0, 2.0)
        inputs = {
            **base_inputs,
            "g": g,
            "beta": torch.rand(2, 5, 3, device=device),
        }
        original_kernel = gated_deltanet_layer.fused_recurrent_gated_delta_rule
        patched_kernel = lambda: gated_deltanet_layer.fused_recurrent_gated_delta_rule
        patch_context = _maybe_patch_gated_deltanet_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    else:
        raise AssertionError(f"Unhandled FLA final-state readout case: {case}")

    causal_out, expected_state = original_kernel(**inputs)
    expected_out = _expected_final_state_readout(
        inputs["q"],
        inputs["k"],
        expected_state,
        scale=inputs["scale"],
        use_qk_l2norm_in_kernel=use_l2,
    )
    torch.testing.assert_close(
        causal_out[:, -1],
        expected_out[:, -1],
        rtol=1e-4,
        atol=1e-4,
    )
    assert not torch.allclose(causal_out, expected_out, rtol=1e-5, atol=1e-5)

    with patch_context:
        out, state = patched_kernel()(**inputs)

    torch.testing.assert_close(out, expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, expected_state, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("case", "chunk_kernel"),
    [
        ("linear_attn", "chunk"),
        ("linear_attn", "fused_chunk"),
        ("gla", "chunk"),
        ("gla", "fused_chunk"),
        ("deltanet", "chunk"),
        ("gated_deltanet", "chunk"),
    ],
)
@requires_cuda
def test_final_state_readout_chunk_kernels_match_selected_final_state(
    case: str,
    chunk_kernel: str,
):
    torch.manual_seed(0)

    import fla.layers.delta_net as deltanet_layer
    import fla.layers.gated_deltanet as gated_deltanet_layer
    import fla.layers.gla as gla_layer
    import fla.layers.linear_attn as linear_attn_layer
    from pfns.model.fla_patches import (
        _maybe_patch_deltanet_with_stateless_recurrent,
        _maybe_patch_gated_deltanet_with_stateless_recurrent,
        _maybe_patch_gla_with_stateless_recurrent,
        _maybe_patch_linear_attn_with_stateless_recurrent,
    )

    device = torch.device("cuda")
    base_inputs = {
        "q": torch.randn(2, 80, 3, 4, device=device),
        "k": torch.randn(2, 80, 3, 4, device=device),
        "v": torch.randn(2, 80, 3, 6, device=device),
        "scale": 0.5,
        "initial_state": torch.randn(2, 3, 4, 6, device=device),
        "output_final_state": True,
    }
    use_l2 = False

    if case == "linear_attn":
        recurrent_inputs = {**base_inputs, "normalize": False}
        chunk_inputs = dict(recurrent_inputs)
        if chunk_kernel == "chunk":
            chunk_inputs["head_first"] = False
        original_recurrent = linear_attn_layer.fused_recurrent_linear_attn
        patched_kernel = (
            lambda: linear_attn_layer.chunk_linear_attn
            if chunk_kernel == "chunk"
            else linear_attn_layer.fused_chunk_linear_attn
        )
        patch_context = _maybe_patch_linear_attn_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "gla":
        g = torch.randn(2, 80, 3, 4, device=device).clamp(-2.0, 2.0)
        recurrent_inputs = {**base_inputs, "gk": g}
        chunk_inputs = {**base_inputs, "g": g}
        original_recurrent = gla_layer.fused_recurrent_gla
        patched_kernel = (
            lambda: gla_layer.chunk_gla
            if chunk_kernel == "chunk"
            else gla_layer.fused_chunk_gla
        )
        patch_context = _maybe_patch_gla_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "deltanet":
        recurrent_inputs = {
            **{
                name: tensor.to(torch.bfloat16)
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
                else tensor
                for name, tensor in base_inputs.items()
            },
            "beta": torch.rand(2, 80, 3, device=device, dtype=torch.bfloat16),
            "use_qk_l2norm_in_kernel": True,
            "head_first": False,
        }
        chunk_inputs = dict(recurrent_inputs)
        use_l2 = True
        original_recurrent = deltanet_layer.chunk_delta_rule
        patched_kernel = lambda: deltanet_layer.chunk_delta_rule
        patch_context = _maybe_patch_deltanet_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    elif case == "gated_deltanet":
        recurrent_inputs = {
            **base_inputs,
            "g": -torch.nn.functional.softplus(torch.randn(2, 80, 3, device=device)),
            "beta": torch.rand(2, 80, 3, device=device),
            "use_qk_l2norm_in_kernel": True,
        }
        chunk_inputs = dict(recurrent_inputs)
        use_l2 = True
        original_recurrent = gated_deltanet_layer.fused_recurrent_gated_delta_rule
        patched_kernel = lambda: gated_deltanet_layer.chunk_gated_delta_rule
        patch_context = _maybe_patch_gated_deltanet_with_stateless_recurrent(
            False,
            final_state_readout=True,
        )
    else:
        raise AssertionError(f"Unhandled FLA final-state readout case: {case}")

    _, expected_state = original_recurrent(**recurrent_inputs)
    expected_out = _expected_final_state_readout(
        recurrent_inputs["q"],
        recurrent_inputs["k"],
        expected_state,
        scale=recurrent_inputs["scale"],
        use_qk_l2norm_in_kernel=use_l2,
    )

    with patch_context:
        out, state = patched_kernel()(**chunk_inputs)

    rtol, atol = (1e-3, 1e-3) if case == "gated_deltanet" else (1e-4, 1e-4)
    torch.testing.assert_close(out, expected_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(state, expected_state, rtol=rtol, atol=atol)


@pytest.mark.filterwarnings(
    "ignore:ShortConvolution is crucial to the performance.*:UserWarning"
)
@requires_cuda
def test_final_state_readout_gated_deltanet_backbone_training_supports_backward():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("This regression test mirrors the bf16 training path.")

    torch.manual_seed(0)
    from pfns.model.backbones import FLABackboneConfig

    config_kwargs = fla_model_config_kwargs("gated_deltanet")
    config_kwargs["use_short_conv"] = False
    backbone = FLABackboneConfig(
        model_type="gated_deltanet",
        config_kwargs=config_kwargs,
        final_state_readout=True,
    ).create_backbone(
        ninp=int(config_kwargs["hidden_size"]),
        attention_between_features=False,
    )
    backbone.train()
    backbone = backbone.to("cuda")
    x = torch.randn(
        1,
        6,
        1,
        int(config_kwargs["hidden_size"]),
        device="cuda",
        requires_grad=True,
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = backbone(x, single_eval_pos=3)
    out.float().sum().backward()

    assert x.grad is not None
    assert any(
        parameter.grad is not None
        for parameter in backbone.parameters()
        if parameter.requires_grad
    )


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


def test_final_state_readout_cached_stateless_path_skips_self_term():
    import fla.layers.delta_net as deltanet_layer

    backbone = build_fla_backbone("deltanet", final_state_readout=True)

    torch.manual_seed(0)
    q = torch.randn(2, 1, 3, 4)
    k = torch.randn(2, 1, 3, 4)
    v = torch.randn(2, 1, 3, 6)
    beta = torch.rand(2, 1, 3)
    initial_state = torch.randn(2, 3, 4, 6)
    scale = 0.5

    with ExitStack() as stack:
        for ctx in backbone._patch_contexts(use_custom_recurrent=True):
            stack.enter_context(ctx)
        out, _ = deltanet_layer.fused_recurrent_delta_rule(
            q=q,
            k=k,
            v=v,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
        )

    expected = torch.einsum("bthd,bhdm->bthm", q * scale, initial_state)
    self_term = (q * scale * k).sum(-1, keepdim=True) * beta.unsqueeze(-1)
    self_term = self_term * (v - torch.einsum("bthd,bhdm->bthm", k, initial_state))

    torch.testing.assert_close(out, expected)
    assert not torch.allclose(out, expected + self_term)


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


def test_final_state_readout_stateless_gla_handles_4d_and_5d_readout_shapes():
    torch.manual_seed(0)

    import fla.layers.gla as gla_layer
    from pfns.model.fla_patches import _maybe_patch_gla_with_stateless_recurrent

    batch_size = 2
    flat_len = 3
    num_heads = 2
    key_dim = 4
    value_dim = 5
    scale = 0.5

    q = torch.randn(batch_size * flat_len, 1, num_heads, key_dim)
    k = torch.randn(batch_size * flat_len, 1, num_heads, key_dim)
    v = torch.randn(batch_size * flat_len, 1, num_heads, value_dim)
    gk = torch.randn(batch_size * flat_len, 1, num_heads, key_dim)
    initial_state = torch.randn(batch_size, num_heads, key_dim, value_dim)

    expected_4d = torch.einsum(
        "blthk,bhkv->blthv",
        q.reshape(batch_size, flat_len, 1, num_heads, key_dim) * scale,
        initial_state,
    ).reshape(batch_size * flat_len, 1, num_heads, value_dim)

    with _maybe_patch_gla_with_stateless_recurrent(
        True,
        final_state_readout=True,
    ):
        out_4d, _ = gla_layer.fused_recurrent_gla(
            q=q,
            k=k,
            v=v,
            gk=gk,
            scale=scale,
            initial_state=initial_state,
        )

        out_5d, _ = gla_layer.fused_recurrent_gla(
            q=q.reshape(batch_size, flat_len, 1, num_heads, key_dim),
            k=k.reshape(batch_size, flat_len, 1, num_heads, key_dim),
            v=v.reshape(batch_size, flat_len, 1, num_heads, value_dim),
            gk=gk.reshape(batch_size, flat_len, 1, num_heads, key_dim),
            scale=scale,
            initial_state=initial_state,
        )

    torch.testing.assert_close(out_4d, expected_4d)
    torch.testing.assert_close(
        out_5d,
        expected_4d.reshape(batch_size, flat_len, 1, num_heads, value_dim),
    )


def _matching_backbones(model_type, *, chunk_size=None):
    reference = build_fla_backbone(model_type, train=True)
    candidate = build_fla_backbone(model_type, train=True, cache_chunk_size=chunk_size)
    candidate.load_state_dict(reference.state_dict())
    return reference.cuda(), candidate.cuda()


def _split_inputs(model_type, train_len, test_len):
    x = torch.randn(2, train_len + test_len, fla_hidden_size(model_type), device="cuda")
    return x[:, :train_len], x[:, train_len:]


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_fla_test_cache_matches_naive(model_type: str):
    torch.manual_seed(0)
    backbone = build_fla_backbone(model_type, train=True)
    if model_type == "gated_deltanet":
        backbone.eval()
    backbone = backbone.cuda()
    train_x, test_x = _split_inputs(model_type, train_len=12, test_len=8)

    def fresh_cache():
        _, cache = backbone._run_fla(train_x)
        assert cache is not None
        return cache

    with torch.no_grad():
        out_full, _ = backbone._run_fla(torch.cat([train_x, test_x], dim=1))
        out_full_test = out_full[:, train_x.size(1):]
        out_naive = backbone._run_test_with_cache_naive(
            test_x, fresh_cache(), use_custom_recurrent=False, use_custom_shortconv=False
        )
        out_fast = backbone._run_test_with_cache(test_x, fresh_cache())
        out_cached_repeat = _run_repeated_cache_reference(
            backbone, test_x, fresh_cache(), use_custom_recurrent=False, use_custom_shortconv=False
        )

        perm = torch.randperm(test_x.size(1), device=test_x.device)
        out_swapped = backbone._run_test_with_cache(test_x[:, perm], fresh_cache())
        out_swapped = out_swapped[:, perm.argsort()]

        test_x_pert = test_x.clone()
        test_x_pert[:, 0] += 10.0
        out_pert = backbone._run_test_with_cache(test_x_pert, fresh_cache())

    rtol, atol = fla_cache_equivalence_tolerances(model_type)
    torch.testing.assert_close(out_fast, out_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_cached_repeat, out_fast, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_cached_repeat, out_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_fast, out_swapped, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_fast[:, 1:], out_pert[:, 1:], rtol=rtol, atol=atol)
    assert not torch.allclose(out_full_test, out_fast, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_fla_cache_allows_train_gradients(model_type: str):
    torch.manual_seed(0)
    backbone_naive, backbone_fast = _matching_backbones(model_type)
    train_x_base, test_x = _split_inputs(model_type, train_len=12, test_len=8)

    train_x_naive = train_x_base.clone().requires_grad_(True)
    _, past_naive = backbone_naive._run_fla(train_x_naive)
    assert past_naive is not None
    # For mamba2, native FLA doesn't support gradients through cache, so use custom recurrent
    use_custom_for_naive = model_type == "mamba2"
    out_naive = backbone_naive._run_test_with_cache_naive(
        test_x, past_naive, use_custom_recurrent=use_custom_for_naive, use_custom_shortconv=True # to allow gradients through shortconv cache
    )
    out_naive.sum().backward()

    train_x_fast = train_x_base.clone().requires_grad_(True)
    _, past_fast = backbone_fast._run_fla(train_x_fast)
    assert past_fast is not None
    out_fast = backbone_fast._run_test_with_cache(test_x, past_fast)
    out_fast.sum().backward()

    assert train_x_naive.grad is not None, f"train_x_naive.grad is None for {model_type}"
    assert train_x_fast.grad is not None, f"train_x_fast.grad is None for {model_type}"
    
    rtol, atol = fla_tolerances(model_type)
    torch.testing.assert_close(train_x_fast.grad, train_x_naive.grad, rtol=rtol, atol=atol)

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


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_stateless_matches_repeated_cache_outputs_and_grads(model_type: str):
    torch.manual_seed(0)
    backbone_stateless, backbone_reference = _matching_backbones(model_type)
    train_x_base, test_x_base = _split_inputs(model_type, train_len=6, test_len=4)

    train_x_stateless = train_x_base.clone().requires_grad_(True)
    test_x_stateless = test_x_base.clone().requires_grad_(True)
    _, past_stateless = backbone_stateless._run_fla(train_x_stateless)
    assert past_stateless is not None
    out_stateless = backbone_stateless._run_test_with_cache(test_x_stateless, past_stateless)
    out_stateless.sum().backward()

    train_x_ref = train_x_base.clone().requires_grad_(True)
    test_x_ref = test_x_base.clone().requires_grad_(True)
    _, past_ref = backbone_reference._run_fla(train_x_ref)
    assert past_ref is not None

    out_ref = _run_repeated_cache_reference(
        backbone_reference,
        test_x_ref,
        past_ref,
        use_custom_recurrent=False,
        use_custom_shortconv=True,
    )
    
    out_ref.sum().backward()

    rtol, atol = fla_tolerances(model_type)

    torch.testing.assert_close(out_stateless, out_ref, rtol=rtol, atol=atol)
    
    # Mamba2's native mamba_chunk_scan_combined doesn't support gradients through initial_states,
    # so we only compare gradients for non-mamba2 models
    if model_type != "mamba2":
        torch.testing.assert_close(train_x_stateless.grad, train_x_ref.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(test_x_stateless.grad, test_x_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@pytest.mark.parametrize(
    "batch_size,train_len,test_len,size",
    [
        (1, 8, 4, "small"),
        (2, 8, 1, "small"),
        (2, 8, 6, "medium"),
        (2, 128, 8, "small"),
        (2, 256, 8, "small"),
    ],
)
@requires_cuda
def test_cache_matches_naive_across_shapes(model_type, batch_size, train_len, test_len, size):
    torch.manual_seed(42)
    # DeltaNet switches to a chunk kernel at 64 tokens that requires bf16.
    use_bf16 = model_type == "deltanet" and train_len >= 64
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    backbone = build_fla_backbone(model_type, train=True, size=size).to("cuda", dtype=dtype)
    embed_dim = fla_hidden_size(model_type, size=size)
    train_x = torch.randn(batch_size, train_len, embed_dim, device="cuda", dtype=dtype)
    test_x = torch.randn(batch_size, test_len, embed_dim, device="cuda", dtype=dtype)

    with torch.no_grad():
        _, past = backbone._run_fla(train_x)
        assert past is not None
        reference_cache = backbone._copy_cache(past)
        out_fast = backbone._run_test_with_cache(test_x, past)
        out_naive = backbone._run_test_with_cache_naive(
            test_x,
            reference_cache,
            use_custom_recurrent=False,
            use_custom_shortconv=False,
        )

    rtol, atol = fla_tolerances(model_type)
    if use_bf16:
        rtol, atol = max(rtol, 5e-3), max(atol, 5e-3)
    torch.testing.assert_close(out_fast, out_naive, rtol=rtol, atol=atol)


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_model_parameter_gradients(model_type: str):
    """Test that model parameter gradients match between naive and fast implementations."""
    torch.manual_seed(0)
    backbone_naive, backbone_fast = _matching_backbones(model_type)
    embed_dim = fla_hidden_size(model_type)
    train_x = torch.randn(2, 8, embed_dim, device="cuda")
    test_x = torch.randn(2, 4, embed_dim, device="cuda")

    train_x_naive = train_x.detach().clone().requires_grad_(True)
    _, past_naive = backbone_naive._run_fla(train_x_naive)
    # mamba2 & gated_deltanet: native kernels don't support correct gradients through cache for model parameters
    use_custom = model_type in {"mamba2", "gated_deltanet"}
    out_naive = backbone_naive._run_test_with_cache_naive(
        test_x, past_naive, use_custom_recurrent=use_custom, use_custom_shortconv=True
    )
    out_naive.sum().backward()

    train_x_fast = train_x.detach().clone().requires_grad_(True)
    _, past_fast = backbone_fast._run_fla(train_x_fast)
    out_fast = backbone_fast._run_test_with_cache(test_x, past_fast)
    out_fast.sum().backward()

    rtol, atol = fla_tolerances(model_type)
    rtol, atol = max(rtol, 1e-5), max(atol, 1e-5)
    if model_type == "mamba2":
        rtol, atol = max(rtol, 5e-3), max(atol, 5e-3)

    for (name_naive, param_naive), (name_fast, param_fast) in zip(
        backbone_naive.named_parameters(), backbone_fast.named_parameters()
    ):
        assert name_naive == name_fast, f"Parameter name mismatch: {name_naive} vs {name_fast}"
        if param_naive.grad is None and param_fast.grad is None:
            continue
        assert param_naive.grad is not None, f"param_naive.grad is None for {name_naive}"
        assert param_fast.grad is not None, f"param_fast.grad is None for {name_fast}"
        torch.testing.assert_close(
            param_fast.grad, param_naive.grad, rtol=rtol, atol=atol,
            msg=f"Gradient mismatch for parameter {name_naive}"
        )


@pytest.mark.parametrize("model_type", FLA_MODEL_TYPES)
@requires_cuda
def test_outputs_different_from_autoregressive(model_type: str):
    """Stateless parallel outputs should differ from autoregressive full-sequence outputs."""
    torch.manual_seed(42)
    backbone = build_fla_backbone(model_type, train=True)
    device = torch.device("cuda")
    backbone = backbone.to(device)

    batch_size = 2
    embed_dim = fla_hidden_size(model_type)
    train_len = 8
    test_len = 4
    full_len = train_len + test_len

    full_x = torch.randn(batch_size, full_len, embed_dim, device=device)
    train_x = full_x[:, :train_len]
    test_x = full_x[:, train_len:]

    with torch.no_grad():
        out_full, _ = backbone._run_fla(full_x)
        out_full_test = out_full[:, train_len:]

        _, past = backbone._run_fla(train_x)
        out_cached = backbone._run_test_with_cache(test_x, past)

    assert not torch.allclose(out_full_test, out_cached, rtol=1e-4, atol=1e-4), (
        "Stateless cached output should differ from full autoregressive output"
    )


if __name__ == "__main__":
    test_fla_test_cache_matches_naive("deltanet")
    test_fla_cache_allows_train_gradients("deltanet")
    test_fla_cache_chunking_matches_gradients("deltanet")
    test_stateless_matches_repeated_cache_outputs_and_grads("deltanet")
