import math
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LambdaLR


def find_project_root(start: str | Path) -> Path:
    """Walk upward from `start` until the project root is found."""
    start_path = Path(start).resolve()
    candidates = (start_path, *start_path.parents)
    for path in candidates:
        if (path / "PFNs" / "pfns").is_dir() and (path / "PFNs" / "configs").is_dir():
            return path
    raise RuntimeError(f"Could not find repo root from {start_path}.")


def build_exp_outputs_path(start: str | Path, *parts: str) -> Path:
    """Build a path under the project-level `exp_outputs` directory."""
    return find_project_root(start) / "exp_outputs" / Path(*parts)


# copied from huggingface
def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    min_lr=0.0,
    num_cycles=0.5,
    last_epoch=-1,
):
    """Create a schedule with a learning rate that decreases following the
    values of the cosine function between 0 and `pi * cycles` after a warmup
    period during which it increases linearly between 0 and 1.
    The first warmup step is strictly positive (no exact zero-LR step), and
    cosine decay approaches `min_lr`.
    """

    if min_lr < 0.0:
        raise ValueError("min_lr must be >= 0.")

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # Start warmup at a non-zero multiplier on the first step.
            return float(current_step + 1) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0,
            0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)),
        )

    if min_lr == 0.0:
        return LambdaLR(optimizer, lr_lambda, last_epoch)

    lr_lambdas = []
    for param_group in optimizer.param_groups:
        base_lr = float(param_group["lr"])
        if base_lr <= 0.0:
            min_lr_ratio = 0.0
        else:
            min_lr_ratio = min(1.0, max(0.0, float(min_lr) / base_lr))

        def scaled_lr_lambda(current_step, min_lr_ratio=min_lr_ratio):
            base_multiplier = lr_lambda(current_step)
            return min_lr_ratio + (1.0 - min_lr_ratio) * base_multiplier

        lr_lambdas.append(scaled_lr_lambda)

    return LambdaLR(optimizer, lr_lambdas, last_epoch)


def set_locals_in_self(locals):
    """
    Call this function like `set_locals_in_self(locals())` to set all local variables as object variables.
    Especially useful right at the beginning of `__init__`.
    :param locals: `locals()`
    """
    self = locals["self"]
    for var_name, val in locals.items():
        if var_name != "self":
            setattr(self, var_name, val)


def get_default_device():
    """
    Functional version of default_device, very helpful with submitit.
    """
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def torch_nanmean(x, axis=0, return_nanshare=False):
    num = torch.where(torch.isnan(x), torch.full_like(x, 0), torch.full_like(x, 1)).sum(
        axis=axis
    )
    value = torch.where(torch.isnan(x), torch.full_like(x, 0), x).sum(axis=axis)
    if return_nanshare:
        return value / num, 1.0 - num / x.shape[axis]
    return value / num


def strip_compiled_state_dict_prefix(
    state_dict: dict[str, object],
) -> tuple[dict[str, object], str | None]:
    prefixes = ("_orig_mod.", "module._orig_mod.")
    for prefix in prefixes:
        if state_dict and all(key.startswith(prefix) for key in state_dict.keys()):
            stripped = {key[len(prefix):]: value for key, value in state_dict.items()}
            return stripped, prefix
    return state_dict, None


def torch_nanstd(x, axis=0):
    num = torch.where(torch.isnan(x), torch.full_like(x, 0), torch.full_like(x, 1)).sum(
        axis=axis
    )
    value = torch.where(torch.isnan(x), torch.full_like(x, 0), x).sum(axis=axis)
    mean = value / num
    mean_broadcast = torch.repeat_interleave(
        mean.unsqueeze(axis), x.shape[axis], dim=axis
    )
    return torch.sqrt(
        torch.nansum(torch.square(mean_broadcast - x), axis=axis) / (num - 1)
    )


def normalize_data(data, normalize_positions=-1, return_scaling=False):
    if normalize_positions > 0:
        mean = torch_nanmean(data[:normalize_positions], axis=0)
        std = torch_nanstd(data[:normalize_positions], axis=0) + 0.000001
    else:
        mean = torch_nanmean(data, axis=0)
        std = torch_nanstd(data, axis=0) + 0.000001
    data = (data - mean) / std
    data = torch.clip(data, min=-100, max=100)

    if return_scaling:
        return data, (mean, std)
    return data


# NOP decorator for python with statements (x = NOP(); with x:)
class NOP:
    def __enter__(self):
        pass

    def __exit__(self, type, value, traceback):
        pass


def check_compatibility(dl):
    if hasattr(dl, "num_outputs"):
        print(
            "`num_outputs` for the DataLoader is deprecated. It is assumed to be 1 from now on."
        )
        assert dl.num_outputs != 1, (
            "We assume num_outputs to be 1. Instead of the num_ouputs change your loss."
            "We specify the number of classes in the CE loss."
        )
