"""Chunked floored-ridge Recursive Least Squares (RLS) inference for frozen DeltaNet."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def chunked_rls_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    lam: float = 2.0,
    gamma: float = 0.01,
    norm_lam: bool = False,
    test_beta: str = "orig",
    chunk_size: int = 256,
    weight_mode: str = "linear",
    train_len: int | None = None,
    orig_chunk=None,
    diag_log: dict | None = None,
    **kwargs,
):
    """Exact chunked floored-ridge RLS replacement for fla.layers.delta_net.chunk_delta_rule.

    Solves the weighted ridge problem:
        S_t = (G_t + reg_t I)^{-1} H_t,   reg_t = lam * w_scale + gamma * W_t
    with O(T * d^2) complexity via block Cholesky / Woodbury updates across chunks.
    """
    if kwargs.get("cu_seqlens", None) is not None or kwargs.get("head_first", False):
        raise NotImplementedError(f"Unsupported kwargs for RLS kernel: {kwargs}")

    # Test-time readout from cached S_N (two-pass incontext_fit / incontext_predict path)
    if initial_state is not None:
        b_test = torch.zeros_like(beta) if test_beta == "zero" else beta
        return orig_chunk(
            q,
            k,
            v,
            b_test,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    orig_dtype = q.dtype
    B, T, H, D = k.shape
    Dv = v.shape[-1]
    if scale is None:
        scale = D ** -0.5

    # Single-pass safety: if both context and test queries arrive in one tensor,
    # fit S_train on [0:train_len] and read out [train_len:T] without updating S.
    active_T = min(T, int(train_len)) if (train_len is not None and 0 < int(train_len) < T) else T
    has_tail_test = active_T < T

    with torch.amp.autocast("cuda", enabled=False):
        qf = q[:, :active_T].float()
        kf = k[:, :active_T].float()
        vf = v[:, :active_T].float()
        bf = beta[:, :active_T].float().clamp(min=1e-5, max=0.95)

        if use_qk_l2norm_in_kernel:
            qf = F.normalize(qf, p=2, dim=-1)
            kf = F.normalize(kf, p=2, dim=-1)
        qf = qf * scale

        w = (bf / (1.0 - bf)) if weight_mode == "odds" else bf

        eye = torch.eye(D, device=kf.device, dtype=torch.float32).view(1, 1, D, D)
        G_raw = torch.zeros((B, H, D, D), device=kf.device, dtype=torch.float32)
        H_mat = torch.zeros((B, H, D, Dv), device=kf.device, dtype=torch.float32)
        W_sum = torch.zeros((B, H, 1, 1), device=kf.device, dtype=torch.float32)

        out = torch.empty((B, active_T, H, Dv), device=kf.device, dtype=torch.float32)

        def _compute_reg(w_sum: torch.Tensor, count: int) -> torch.Tensor:
            if norm_lam:
                if count == 0:
                    return torch.full_like(w_sum, max(lam, 1e-4))
                w_mean = (w_sum / float(count)).clamp(min=1e-4)
                return (lam * w_mean + gamma * w_sum).clamp(min=1e-4)
            return (lam + gamma * w_sum).clamp(min=1e-4)

        start = 0
        while start < active_T:
            step = min(64, chunk_size) if start < 512 else chunk_size
            end = min(start + step, active_T)

            qc = qf[:, start:end].permute(0, 2, 1, 3)
            kc = kf[:, start:end].permute(0, 2, 1, 3)
            vc = vf[:, start:end].permute(0, 2, 1, 3)
            wc = w[:, start:end].permute(0, 2, 1)

            reg = _compute_reg(W_sum, start)
            G_reg = G_raw + reg * eye

            L_G = torch.linalg.cholesky(G_reg)
            S_prev = torch.cholesky_solve(H_mat, L_G)
            P_prev = torch.cholesky_inverse(L_G)

            U = torch.matmul(kc, P_prev)
            R = vc - torch.matmul(kc, S_prev)
            A = torch.matmul(U, kc.transpose(-1, -2))
            A.diagonal(dim1=-2, dim2=-1).add_(1.0 / wc)

            L_A = torch.linalg.cholesky(A)
            UR_tilde = torch.linalg.solve_triangular(
                L_A, torch.cat([U, R], dim=-1), upper=False
            )
            U_tilde = UR_tilde[..., :D]
            Z_tilde = UR_tilde[..., D:]

            attn = torch.tril(torch.matmul(qc, U_tilde.transpose(-1, -2)))
            oc = torch.matmul(qc, S_prev) + torch.matmul(attn, Z_tilde)
            out[:, start:end] = oc.permute(0, 2, 1, 3)

            wk = kc * wc.unsqueeze(-1)
            G_raw = G_raw + torch.matmul(wk.transpose(-1, -2), kc)
            H_mat = H_mat + torch.matmul(wk.transpose(-1, -2), vc)
            W_sum = W_sum + wc.sum(dim=-1).unsqueeze(-1).unsqueeze(-1)
            start = end

        final_state = None
        if output_final_state or has_tail_test:
            reg = _compute_reg(W_sum, active_T)
            G_reg = G_raw + reg * eye
            L_G = torch.linalg.cholesky(G_reg)
            S_final = torch.cholesky_solve(H_mat, L_G)
            if diag_log is not None:
                evals = torch.linalg.eigvalsh(G_reg)
                cond = (evals[..., -1] / evals[..., 0].clamp(min=1e-12)).mean().item()
                snorm = S_final.norm(dim=(-2, -1)).mean().item()
                diag_log.setdefault(active_T, []).append((snorm, cond))
            final_state = S_final.to(orig_dtype)

        out_ctx = out.to(orig_dtype)

    if has_tail_test:
        b_tail = torch.zeros_like(beta[:, active_T:]) if test_beta == "zero" else beta[:, active_T:]
        out_test, tail_state = orig_chunk(
            q[:, active_T:],
            k[:, active_T:],
            v[:, active_T:],
            b_tail,
            scale=scale,
            initial_state=final_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )
        return torch.cat([out_ctx, out_test], dim=1), (tail_state if output_final_state else None)

    return out_ctx, (final_state if output_final_state else None)


@contextlib.contextmanager
def patch_deltanet_rls(
    *,
    lam: float = 2.0,
    gamma: float = 0.01,
    norm_lam: bool = False,
    test_beta: str = "orig",
    chunk_size: int = 256,
    weight_mode: str = "linear",
    train_len: int | None = None,
    diag_log: dict | None = None,
):
    """Temporarily monkey-patch fla.layers.delta_net.chunk_delta_rule with chunked RLS."""
    import fla.layers.delta_net as deltanet_layer

    orig_chunk = deltanet_layer.chunk_delta_rule

    def _wrapped(*a: Any, **kw: Any):
        return chunked_rls_delta_rule(
            *a,
            lam=lam,
            gamma=gamma,
            norm_lam=norm_lam,
            test_beta=test_beta,
            chunk_size=chunk_size,
            weight_mode=weight_mode,
            train_len=train_len,
            orig_chunk=orig_chunk,
            diag_log=diag_log,
            **kw,
        )

    deltanet_layer.chunk_delta_rule = _wrapped
    try:
        yield
    finally:
        deltanet_layer.chunk_delta_rule = orig_chunk


class RLSDeltaNetModelWrapper(nn.Module):
    """Wraps a frozen PFN/DeltaNet model to execute floored-ridge RLS during inference."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        lam: float = 2.0,
        gamma: float = 0.01,
        norm_lam: bool = False,
        test_beta: str = "orig",
        chunk_size: int = 256,
        weight_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.lam = float(lam)
        self.gamma = float(gamma)
        self.norm_lam = bool(norm_lam)
        self.test_beta = str(test_beta)
        self.chunk_size = int(chunk_size)
        self.weight_mode = str(weight_mode)
        backbone = getattr(base_model, "transformer_layers", None)
        if backbone is not None and hasattr(backbone, "deltanet_beta_decay"):
            backbone.deltanet_beta_decay = "none"

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def _patch(self, train_len: int | None = None):
        return patch_deltanet_rls(
            lam=self.lam,
            gamma=self.gamma,
            norm_lam=self.norm_lam,
            test_beta=self.test_beta,
            chunk_size=self.chunk_size,
            weight_mode=self.weight_mode,
            train_len=train_len,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        train_len = kwargs.get("single_eval_pos", None)
        if train_len is None and len(args) >= 3 and isinstance(args[2], int):
            train_len = args[2]
        with self._patch(train_len=train_len):
            return self.base_model(*args, **kwargs)

    def incontext_fit(self, *args: Any, **kwargs: Any) -> Any:
        with self._patch(train_len=None):
            return self.base_model.incontext_fit(*args, **kwargs)

    def incontext_predict(self, *args: Any, **kwargs: Any) -> Any:
        with self._patch(train_len=None):
            return self.base_model.incontext_predict(*args, **kwargs)
