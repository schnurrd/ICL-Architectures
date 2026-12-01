"""Per-layer, per-head write-rate (beta) schedules for DeltaNet inference."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ScheduleMode = Literal["parametric", "logit_shift_table", "replace_table"]


def find_deltanet_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    from fla.layers import DeltaNet

    layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, DeltaNet)
        and getattr(module, "use_beta", True)
        and getattr(module, "b_proj", None) is not None
    ]
    if not layers:
        raise RuntimeError("No DeltaNet layers with use_beta=True and b_proj found in model.")
    return layers


def configure_online_inverse(
    model: nn.Module,
    *,
    t0: int = 256,
    tokens_per_step: int = 1,
) -> nn.Module:
    """Enable native zero-shot online_inverse write-rate decay on a DeltaNet model."""
    backbone = getattr(model, "transformer_layers", None)
    if backbone is None or not hasattr(backbone, "deltanet_beta_decay"):
        raise RuntimeError(
            "Expected model.transformer_layers with deltanet_beta_decay; check checkpoint backbone."
        )
    backbone.deltanet_beta_decay = "online_inverse"
    backbone.deltanet_beta_decay_t0 = int(t0)
    backbone.deltanet_beta_decay_tokens_per_step = int(tokens_per_step)
    return model


def _extract_start_pos(args: tuple[Any, ...], kwargs: dict[str, Any], layer_idx: int) -> int:
    past = kwargs.get("past_key_values", None)
    if past is None:
        for arg in args[1:]:
            if hasattr(arg, "get_seq_length"):
                past = arg
                break
    if past is None:
        return 0
    try:
        return int(past.get_seq_length(layer_idx))
    except TypeError:
        return int(past.get_seq_length())


class OracleBetaSchedule(nn.Module):
    """Per-layer, per-head write-rate schedule injected at DeltaNet b_proj."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        mode: ScheduleMode = "parametric",
        max_len: int = 8192,
        t_start: int = 0,
        init_tau: float = 256.0,
        init_alpha: float = 0.5,
        init_replace_logit: float = -1.0,
        fixed_exact_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mode: ScheduleMode = mode
        self.max_len = int(max_len)
        self.t_start = int(t_start)
        self.fixed_exact_alpha = fixed_exact_alpha

        if mode == "parametric":
            self.log_tau = nn.Parameter(
                torch.full((self.num_layers, self.num_heads), math.log(max(init_tau, 1.0)))
            )
            raw_alpha_val = math.log(math.expm1(max(init_alpha, 1e-4)))
            self.raw_alpha = nn.Parameter(
                torch.full((self.num_layers, self.num_heads), raw_alpha_val)
            )
        elif mode == "logit_shift_table":
            self.delta = nn.Parameter(torch.zeros(self.num_layers, self.num_heads, self.max_len))
        elif mode == "replace_table":
            self.logits = nn.Parameter(
                torch.full((self.num_layers, self.num_heads, self.max_len), float(init_replace_logit))
            )
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")

    @classmethod
    def make_online_inverse(
        cls,
        num_layers: int,
        num_heads: int,
        t0: float = 256.0,
        t_start: int = 0,
    ) -> "OracleBetaSchedule":
        sched = cls(
            num_layers=num_layers,
            num_heads=num_heads,
            mode="parametric",
            t_start=t_start,
            init_tau=t0,
            init_alpha=1.0,
            fixed_exact_alpha=1.0,
        )
        for p in sched.parameters():
            p.requires_grad_(False)
        return sched

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> "OracleBetaSchedule":
        payload = torch.load(Path(ckpt_path), map_location=map_location)
        cfg = payload["schedule_config"]
        sched = cls(
            num_layers=int(cfg["num_layers"]),
            num_heads=int(cfg["num_heads"]),
            mode=cfg["mode"],
            max_len=int(cfg.get("max_len", 8192)),
            t_start=int(cfg.get("t_start", 0)),
            fixed_exact_alpha=cfg.get("fixed_exact_alpha", None),
        )
        sched.load_state_dict(payload["state_dict"])
        sched.eval()
        for p in sched.parameters():
            p.requires_grad_(False)
        return sched

    def get_parametric_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        tau = self.log_tau.exp().clamp(min=1.0)
        if self.fixed_exact_alpha is not None:
            alpha = torch.full_like(tau, float(self.fixed_exact_alpha))
        else:
            alpha = F.softplus(self.raw_alpha)
        return tau, alpha

    def apply_to_b_proj_output(
        self,
        layer_idx: int,
        b_proj_out: torch.Tensor,
        start_pos: int = 0,
        train_len: int | None = None,
        apply_to_test: bool = False,
    ) -> torch.Tensor:
        seq_len = b_proj_out.shape[-2]
        if not apply_to_test and train_len is not None:
            if start_pos >= train_len:
                return b_proj_out
            active_len = min(seq_len, train_len - start_pos)
        else:
            active_len = seq_len

        if active_len <= 0:
            return b_proj_out

        active = b_proj_out[..., :active_len, :]
        pos = torch.arange(
            start_pos,
            start_pos + active_len,
            device=b_proj_out.device,
            dtype=torch.float32,
        )

        if self.mode == "parametric":
            tau_all, alpha_all = self.get_parametric_values()
            tau = tau_all[layer_idx].to(device=b_proj_out.device, dtype=torch.float32)
            alpha = alpha_all[layer_idx].to(device=b_proj_out.device, dtype=torch.float32)
            steps = (pos - float(self.t_start)).clamp(min=0.0).unsqueeze(-1)
            gain = (1.0 + steps / tau.unsqueeze(0)).pow(-alpha.unsqueeze(0))
            beta_orig = active.float().sigmoid()
            beta_mod = (beta_orig * gain).clamp(min=1e-5, max=1.0 - 1e-5)
            active_mod = torch.logit(beta_mod).to(b_proj_out.dtype)
        elif self.mode == "logit_shift_table":
            idx = pos.long().clamp(min=0, max=self.max_len - 1)
            shift = self.delta[layer_idx, :, idx].transpose(0, 1).to(
                device=b_proj_out.device, dtype=torch.float32
            )
            active_mod = (active.float() + shift).to(b_proj_out.dtype)
        elif self.mode == "replace_table":
            idx = pos.long().clamp(min=0, max=self.max_len - 1)
            tbl = self.logits[layer_idx, :, idx].transpose(0, 1).to(
                device=b_proj_out.device, dtype=b_proj_out.dtype
            )
            active_mod = tbl.expand_as(active)
        else:
            raise ValueError(f"Unsupported mode: {self.mode!r}")

        if active_len == seq_len:
            return active_mod
        return torch.cat([active_mod, b_proj_out[..., active_len:, :]], dim=-2)

    def smoothness_penalty(self) -> torch.Tensor:
        if self.mode == "logit_shift_table":
            diff = self.delta[..., 1:] - self.delta[..., :-1]
            return diff.pow(2).mean()
        if self.mode == "replace_table":
            diff = self.logits[..., 1:] - self.logits[..., :-1]
            return diff.pow(2).mean()
        return self.log_tau.new_zeros(())

    @torch.no_grad()
    def export_schedule_table(self, positions: list[int]) -> list[dict[str, float | int]]:
        rows: list[dict[str, float | int]] = []
        param_device = next(self.parameters()).device
        pos_t = torch.tensor(positions, dtype=torch.float32, device=param_device)

        if self.mode == "parametric":
            tau_all, alpha_all = self.get_parametric_values()
            steps = (pos_t - float(self.t_start)).clamp(min=0.0)
            for l_idx in range(self.num_layers):
                for h_idx in range(self.num_heads):
                    tau = float(tau_all[l_idx, h_idx].item())
                    alpha = float(alpha_all[l_idx, h_idx].item())
                    gains = (1.0 + steps / tau).pow(-alpha)
                    for p, g in zip(positions, gains.tolist()):
                        rows.append(
                            {
                                "layer": l_idx,
                                "head": h_idx,
                                "position": int(p),
                                "value": float(g),
                                "tau": tau,
                                "alpha": alpha,
                            }
                        )
        elif self.mode == "logit_shift_table":
            idx = pos_t.long().clamp(min=0, max=self.max_len - 1)
            vals = self.delta[:, :, idx].cpu()
            for l_idx in range(self.num_layers):
                for h_idx in range(self.num_heads):
                    for k, p in enumerate(positions):
                        rows.append(
                            {
                                "layer": l_idx,
                                "head": h_idx,
                                "position": int(p),
                                "value": float(vals[l_idx, h_idx, k].item()),
                            }
                        )
        elif self.mode == "replace_table":
            idx = pos_t.long().clamp(min=0, max=self.max_len - 1)
            vals = self.logits[:, :, idx].sigmoid().cpu()
            for l_idx in range(self.num_layers):
                for h_idx in range(self.num_heads):
                    for k, p in enumerate(positions):
                        rows.append(
                            {
                                "layer": l_idx,
                                "head": h_idx,
                                "position": int(p),
                                "value": float(vals[l_idx, h_idx, k].item()),
                            }
                        )
        return rows

    def config_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "mode": self.mode,
            "max_len": self.max_len,
            "t_start": self.t_start,
            "fixed_exact_alpha": self.fixed_exact_alpha,
        }


@contextlib.contextmanager
def attach_oracle_beta_hooks(
    model: nn.Module,
    schedule: OracleBetaSchedule | None,
    train_len: int | None = None,
    apply_to_test: bool = False,
    debug_log: list[dict[str, Any]] | None = None,
):
    """Temporarily attach DeltaNet b_proj hooks for a forward/backward pass."""
    if schedule is None:
        yield
        return

    layers = find_deltanet_layers(model)
    handles: list[Any] = []
    current_start_pos: dict[int, int] = {i: 0 for i in range(len(layers))}

    def make_pre_hook(l_idx: int):
        def _pre_hook(_module, args, kwargs):
            current_start_pos[l_idx] = _extract_start_pos(args, kwargs, l_idx)

        return _pre_hook

    def make_b_proj_hook(l_idx: int):
        def _b_proj_hook(_module, _inputs, output):
            start_pos = current_start_pos[l_idx]
            if debug_log is not None and l_idx == 0:
                debug_log.append(
                    {
                        "layer": l_idx,
                        "shape": tuple(output.shape),
                        "dtype": str(output.dtype),
                        "start_pos": start_pos,
                        "train_len": train_len,
                    }
                )
            return schedule.apply_to_b_proj_output(
                layer_idx=l_idx,
                b_proj_out=output,
                start_pos=start_pos,
                train_len=train_len,
                apply_to_test=apply_to_test,
            )

        return _b_proj_hook

    try:
        for l_idx, (_name, layer) in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(make_pre_hook(l_idx), with_kwargs=True))
            handles.append(layer.b_proj.register_forward_hook(make_b_proj_hook(l_idx)))
        yield
    finally:
        for h in handles:
            h.remove()


class OracleBetaModelWrapper(nn.Module):
    """Wraps a frozen PFN/DeltaNet model to inject an OracleBetaSchedule at inference."""

    def __init__(
        self,
        base_model: nn.Module,
        schedule: OracleBetaSchedule,
        *,
        apply_to_test: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.schedule = schedule
        self.apply_to_test = bool(apply_to_test)
        backbone = getattr(base_model, "transformer_layers", None)
        if backbone is not None and hasattr(backbone, "deltanet_beta_decay"):
            backbone.deltanet_beta_decay = "none"

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        train_len = kwargs.get("single_eval_pos", None)
        if train_len is None and len(args) >= 3 and isinstance(args[2], int):
            train_len = args[2]
        with attach_oracle_beta_hooks(
            self.base_model,
            self.schedule,
            train_len=train_len,
            apply_to_test=self.apply_to_test,
        ):
            return self.base_model(*args, **kwargs)

    def incontext_fit(self, *args: Any, **kwargs: Any) -> Any:
        with attach_oracle_beta_hooks(
            self.base_model,
            self.schedule,
            train_len=None,
            apply_to_test=True,
        ):
            return self.base_model.incontext_fit(*args, **kwargs)

    def incontext_predict(self, *args: Any, **kwargs: Any) -> Any:
        if not self.apply_to_test:
            return self.base_model.incontext_predict(*args, **kwargs)
        with attach_oracle_beta_hooks(
            self.base_model,
            self.schedule,
            train_len=None,
            apply_to_test=True,
        ):
            return self.base_model.incontext_predict(*args, **kwargs)


def build_oracle_beta_model(
    base_model: nn.Module,
    *,
    schedule_ckpt: str | Path | None = None,
    t_start: int = 0,
    tau: float = 256.0,
    alpha: float = 0.55,
    apply_to_test: bool = False,
) -> OracleBetaModelWrapper:
    """Build an OracleBetaModelWrapper from a trained checkpoint or parametric values."""
    device = next(base_model.parameters()).device
    if schedule_ckpt is not None:
        schedule = OracleBetaSchedule.from_checkpoint(schedule_ckpt, map_location=device)
    else:
        layers = find_deltanet_layers(base_model)
        num_heads = int(layers[0][1].b_proj.out_features)
        schedule = OracleBetaSchedule(
            num_layers=len(layers),
            num_heads=num_heads,
            mode="parametric",
            t_start=t_start,
            init_tau=tau,
            init_alpha=alpha,
        )
        for p in schedule.parameters():
            p.requires_grad_(False)
    schedule = schedule.to(device)
    return OracleBetaModelWrapper(base_model, schedule, apply_to_test=apply_to_test)
