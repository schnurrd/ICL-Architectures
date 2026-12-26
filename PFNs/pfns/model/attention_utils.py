from __future__ import annotations

import torch
from torch import nn
from fla.modules import RMSNorm


def build_norm(
    d_model: int,
    *,
    enabled: bool,
    norm_type: str = "layernorm",
) -> nn.Module:
    """Build a per-token hidden-state normalization layer."""
    if not enabled:
        return nn.Identity()
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    if norm_type in {"rmsnorm", "rms_norm"}:
        return RMSNorm(d_model)
    raise ValueError(f"Unsupported normalization type: {norm_type}")


def renormalize_state_frobenius(
    state: torch.Tensor,
    *,
    mode: str | None,
    target_norm: float | None = None,
    head_scale: torch.Tensor | None = None,
    eps: float,
) -> torch.Tensor:
    """Renormalize matrix-valued recurrent states over their last two dims."""
    if mode in {None, "none"}:
        return state
    if mode != "sqrt_d_fro":
        raise ValueError(f"Unsupported state renormalization mode: {mode}")

    if target_norm is None:
        target_norm = float(state.shape[-1]) ** 0.5
    current_norm = torch.linalg.matrix_norm(
        state,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    target = state.new_tensor(target_norm)
    if head_scale is not None:
        # Expand per-head scales to `(heads, 1, 1)` so they broadcast over `state`.
        target = target * head_scale[..., None, None]
    scale = target / current_norm.clamp_min(eps)
    return state * scale
