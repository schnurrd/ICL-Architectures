import pytest
import torch

from pfns.model.multi_head_attention import MultiHeadAttention

device = "cuda" if torch.cuda.is_available() else "cpu"
n_batch = 7
nhead = 4
n_seq_q = 534
n_seq_kv = 316
embed_dim = 128

dtype = torch.float16 if device == "cuda" else torch.float32

x_q = torch.randn(n_batch, n_seq_q, embed_dim, device=device, dtype=dtype)
x_kv = torch.randn(n_batch, n_seq_kv, embed_dim, device=device, dtype=dtype)


def _attention(**kwargs):
    d_k = embed_dim // nhead
    defaults = dict(
        input_size=embed_dim, output_size=embed_dim, d_k=d_k, d_v=d_k, nhead=nhead, device=device, dtype=dtype
    )
    return MultiHeadAttention(**{**defaults, **kwargs})


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def test_attention():
    att_ref = torch.nn.MultiheadAttention(
        embed_dim,
        nhead,
        batch_first=True,
        bias=False,
        device=device,
        dtype=dtype,
    )
    att_test = _attention()

    att_test.load_state_dict(
        MultiHeadAttention.convert_torch_nn_multihead_attention_state_dict(
            att_ref.state_dict(), nhead
        )
    )

    y, _ = att_ref(x_q, x_kv, x_kv)
    y_ = att_test(x_q, x_kv)
    _assert_close(y_, y)

    x_q_ = x_q.clone()
    y__ = att_test(x_q_, x_kv, add_input=True)
    _assert_close(y__, y + x_q)

    x_q_ = x_q.clone()
    with torch.no_grad():
        y__ = att_test(
            x_q_,
            x_kv,
            add_input=True,
            allow_inplace=True,
            save_peak_mem_factor=7,
        )
    _assert_close(y__, y + x_q)

    # Multiquery.
    share_kv_across_n_heads = 2
    att_multi_test = _attention(share_kv_across_n_heads=share_kv_across_n_heads)
    w_kv = (
        att_multi_test.w_kv.unsqueeze(2)
        .expand(-1, -1, share_kv_across_n_heads, -1, -1)
        .reshape(2, nhead, embed_dim // nhead, embed_dim)
    )
    state_dict_to_load = {
        "_w_qkv": torch.cat([att_multi_test.w_q.unsqueeze(0), w_kv], dim=0),
        "_w_out": att_multi_test.w_out,
    }
    att_multi_ref = _attention()
    att_multi_ref.load_state_dict(state_dict_to_load)
    y = att_multi_ref(x_q, x_kv)
    y_ = att_multi_test(x_q, x_kv)
    _assert_close(y_, y)


def test_attention_caching():
    att_test = _attention()
    y = att_test(x_q, x_kv, cache_kv=True)
    y_ = att_test(x_q, use_cached_kv=True)
    _assert_close(y_, y)

    # gradients should fail for train part
    x_q_ = x_q.clone().requires_grad_(True)
    with pytest.raises(AssertionError):
        att_test(x_q_, x_kv, cache_kv=True)

    # gradients should not fail for test part
    x_q_ = x_q.clone().requires_grad_(True)
    y_ = att_test(x_q_, x_kv, use_cached_kv=True)
    y_.mean().backward()
    assert x_q_.grad is not None
    grads_with_cache = x_q_.grad.clone()

    # compute gradients without caching
    x_q_ = x_q.clone().requires_grad_(True)
    y_ = att_test(x_q_, x_kv)
    y_.mean().backward()
    assert x_q_.grad is not None

    grads_without_cache = x_q_.grad.clone()
    assert torch.isclose(grads_with_cache, grads_without_cache).all()


def test_attention_caching_with_rope_position_offsets():
    att_test = _attention(use_rope=True)
    train_len = 211
    test_len = 73
    train_x = x_kv[:, :train_len]
    test_x = x_q[:, :test_len]

    baseline = att_test(
        test_x,
        train_x,
        q_position_offset=train_len,
        k_position_offset=0,
    )
    _ = att_test(
        train_x,
        train_x,
        cache_kv=True,
        q_position_offset=0,
        k_position_offset=0,
    )
    cached = att_test(test_x, use_cached_kv=True)

    torch.testing.assert_close(cached, baseline, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_attention_over_batch_above_cuda_grid_limit():
    """Feature attention flattens (batch, items) into the batch dimension, which
    the fused CUDA kernels cannot launch for beyond `MAX_SDPA_BATCH_SIZE`."""
    from pfns.model.multi_head_attention import MAX_SDPA_BATCH_SIZE

    embed_dim_small, n_items, n_features = 32, MAX_SDPA_BATCH_SIZE + 1, 3
    att = _attention(input_size=embed_dim_small, output_size=embed_dim_small, d_k=embed_dim_small // nhead, d_v=embed_dim_small // nhead)
    x = torch.randn(1, n_items, n_features, embed_dim_small, device=device, dtype=dtype)

    with torch.no_grad():
        y = att(x, add_input=True, allow_inplace=True)

    torch.cuda.synchronize()
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
