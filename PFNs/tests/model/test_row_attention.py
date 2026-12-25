import pytest
import torch

from pfns.model.row_attention import DeltaNetRowAttention, LinearRowAttention


RTOL = 1e-5
ATOL = 1e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _build_attn(**kwargs) -> DeltaNetRowAttention:
    defaults = dict(d_model=8, num_heads=2)
    defaults.update(kwargs)
    return DeltaNetRowAttention(**defaults).to(DEVICE)


def _build_linear(**kwargs) -> LinearRowAttention:
    defaults = dict(d_model=8, num_heads=2)
    defaults.update(kwargs)
    return LinearRowAttention(**defaults).to(DEVICE)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("build,train_len,seq_len", [(_build_attn, 4, 6), (_build_linear, 5, 11)])
def test_incontext_fit_predict_matches_eval_forward(build, train_len, seq_len) -> None:
    torch.manual_seed(0)
    attn = build(zero_init=False).eval()
    x = torch.randn(2, seq_len, 3, 8, device=DEVICE)

    with torch.no_grad():
        baseline = attn(x, single_eval_pos=train_len)
        out_fit, state = attn.incontext_fit(x[:, :train_len])
        out_predict = attn.incontext_predict(x[:, train_len:], state)

    _assert_close(torch.cat([out_fit, out_predict], dim=1), baseline)


def test_train_test_split_holds_during_training() -> None:
    """Comb_ST must keep train/test separated in training too, matching
    `FLABackbone.forward`'s `use_split_path` for sequence_mode='Comb_ST'.
    Otherwise the model trains with test-to-test information flow that is
    removed at inference."""
    torch.manual_seed(0)
    attn = _build_attn(zero_init=False)
    x = torch.randn(2, 6, 3, 8, device=DEVICE)
    train_len = 4

    with torch.no_grad():
        attn.eval()
        out_eval = attn(x, single_eval_pos=train_len)
        attn.train()
        out_train = attn(x, single_eval_pos=train_len)

    _assert_close(out_train, out_eval)


def test_closed_form_predict_matches_explicit_recurrence() -> None:
    """incontext_predict uses a closed-form single-step update instead of
    replaying the recurrence against a per-token copy of the state. It must
    agree with explicitly running one delta-rule step per test token."""
    torch.manual_seed(0)
    attn = _build_attn(zero_init=False).eval()
    train_len = 4
    x = torch.randn(2, 9, 3, 8, device=DEVICE)

    with torch.no_grad():
        _, state = attn.incontext_fit(x[:, :train_len])
        actual = attn.incontext_predict(x[:, train_len:], state)

        # Explicit reference: each test token independently applies one
        # delta-rule write to its own copy of the cached state, then reads.
        x_test = x[:, train_len:]
        q, k, v, beta, (bs, nb) = attn._project(x_test)
        S = state["recurrent_state"]
        scale = attn.head_dim**-0.5
        outs = []
        for t in range(q.shape[1]):
            err = beta[:, t].unsqueeze(-1) * (
                v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S)
            )
            S_t = S + torch.einsum("bhk,bhv->bhkv", k[:, t], err)
            outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, S_t))
        expected = attn._project_out(torch.stack(outs, dim=1), bs, nb)

    _assert_close(actual, expected)


# --- causal linear attention row mixer -------------------------------------

def test_linear_closed_form_predict_matches_explicit_recurrence() -> None:
    """The closed-form test read must equal one explicit linear-attention
    write+read per test token against a private copy of the state."""
    torch.manual_seed(0)
    attn = _build_linear(zero_init=False).eval()
    train_len, x = 4, torch.randn(2, 9, 3, 8, device=DEVICE)
    with torch.no_grad():
        _, state = attn.incontext_fit(x[:, :train_len])
        actual = attn.incontext_predict(x[:, train_len:], state)
        q, k, v, (bs, nb) = attn._project(x[:, train_len:])
        S, Z = state["recurrent_state"], state["k_sum"]
        outs = []
        for t in range(q.shape[1]):
            S_t = S + torch.einsum("bhk,bhv->bhkv", k[:, t], v[:, t])
            Z_t = Z + k[:, t]
            num = torch.einsum("bhk,bhkv->bhv", q[:, t], S_t)
            denom = torch.einsum("bhk,bhk->bh", q[:, t], Z_t).unsqueeze(-1)
            outs.append(num / (denom + attn.eps))
        expected = attn._project_out(torch.stack(outs, dim=1), bs, nb)
    _assert_close(actual, expected)


def test_linear_fit_matches_chunked_cpu_fit() -> None:
    """The GPU kernel (or the unchunked fallback) agrees with the chunked CPU fallback."""
    torch.manual_seed(0)
    attn = _build_linear(zero_init=False, chunk_size=None).eval()
    chunked = _build_linear(zero_init=False, chunk_size=2).cpu().eval()
    chunked.load_state_dict(attn.state_dict())
    x = torch.randn(2, 9, 3, 8)
    with torch.no_grad():
        out, state = attn.incontext_fit(x.to(DEVICE))
        expected, expected_state = chunked.incontext_fit(x)
    # The GPU kernel has a relative error of about 1e-3.
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-2)
    for name in expected_state:
        torch.testing.assert_close(state[name].cpu(), expected_state[name], rtol=1e-2, atol=1e-2)


# --- regressions ------------------------------------------------------------
