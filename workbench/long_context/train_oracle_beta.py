from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import glob
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workbench.oracle_beta import OracleBetaSchedule, attach_oracle_beta_hooks, find_deltanet_layers
import pfns.train as pfns_train
from pfns import utils
from pfns.experiments.model_benchmarks.models import load_models_for_benchmark


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fallback_categorical_mask_to_inds(cat_mask):
    if cat_mask is None:
        return None
    if isinstance(cat_mask, torch.Tensor):
        return [torch.where(row)[0].tolist() for row in cat_mask]
    return cat_mask


def _fallback_move_style(style, ref_tensor, device):
    return None if style is None else style.to(device)


def create_prior_get_batch(config: Any):
    prior_cfg = None
    if getattr(config, "priors", None):
        prior_cfg = config.priors[0]
    elif getattr(config, "prior", None) is not None:
        prior_cfg = config.prior
    if prior_cfg is None or not hasattr(prior_cfg, "create_get_batch_method"):
        raise RuntimeError(
            f"Could not extract prior get_batch from config ({type(config).__name__})."
        )
    return prior_cfg.create_get_batch_method()


def compute_batch_loss(
    model: nn.Module,
    config: Any,
    batch: Any,
    single_eval_pos: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
) -> torch.Tensor:
    cat_fn = getattr(pfns_train, "categorical_mask_to_inds", _fallback_categorical_mask_to_inds)
    move_style = getattr(pfns_train, "move_style_and_check_shape", _fallback_move_style)
    move_y_style = getattr(pfns_train, "move_y_style_and_check_shape", _fallback_move_style)
    compute_losses_fn = getattr(pfns_train, "compute_losses", None)

    criterion = getattr(model, "criterion", None)
    if criterion is None:
        criterion = nn.CrossEntropyLoss(reduction="none")
    n_targets = int(getattr(config, "n_targets_per_input", 1))

    x = batch.x.to(device)
    y = batch.y.to(device)
    raw_targets = batch.target_y if getattr(batch, "target_y", None) is not None else batch.y
    targets = raw_targets.to(device)[:, single_eval_pos:]
    categorical_inds = cat_fn(getattr(batch, "categorical_mask", None))

    with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
        output = model(
            x=x,
            y=y,
            style=move_style(getattr(batch, "style", None), batch.x, device),
            y_style=move_y_style(getattr(batch, "y_style", None), batch.y, device),
            categorical_inds=categorical_inds,
            only_return_standard_out=True,
            single_eval_pos=single_eval_pos,
        )

        if compute_losses_fn is not None:
            losses = compute_losses_fn(output, targets, criterion, n_targets)
        elif isinstance(criterion, nn.CrossEntropyLoss):
            logits = output.reshape(-1, output.shape[-1])
            flat_t = targets.reshape(-1)
            valid = ~torch.isnan(flat_t)
            losses_flat = torch.full_like(flat_t, float("nan"), dtype=logits.dtype)
            if valid.any():
                losses_flat[valid] = F.cross_entropy(
                    logits[valid], flat_t[valid].long(), reduction="none"
                )
            losses = losses_flat.reshape(targets.shape)
        else:
            losses = criterion(output, targets)

        loss, _nan_share = utils.torch_nanmean(losses.mean(1), return_nanshare=True)
    return loss


def sample_prior_batch(
    get_batch,
    batch_size: int,
    train_len: int,
    n_test: int,
    num_features: int,
):
    return get_batch(
        batch_size=batch_size,
        seq_len=train_len + n_test,
        num_features=num_features,
        single_eval_pos=train_len,
    )


def build_fixed_val_sets(
    get_batch,
    eval_lens: list[int],
    eval_batches: int,
    batch_size: int,
    n_test: int,
    min_features: int,
    max_features: int,
    seed: int,
) -> dict[int, list[tuple[Any, int]]]:
    seed_everything(seed)
    val_sets: dict[int, list[tuple[Any, int]]] = {}
    for train_len in eval_lens:
        batches = []
        for _ in range(eval_batches):
            nf = random.randint(min_features, max_features)
            b = sample_prior_batch(
                get_batch=get_batch,
                batch_size=batch_size,
                train_len=train_len,
                n_test=n_test,
                num_features=nf,
            )
            batches.append((b, train_len))
        val_sets[train_len] = batches
    return val_sets


@torch.no_grad()
def evaluate_schedule(
    model: nn.Module,
    config: Any,
    val_sets: dict[int, list[tuple[Any, int]]],
    schedule: OracleBetaSchedule | None,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_autocast: bool,
    apply_to_test: bool = False,
) -> dict[int, float]:
    results: dict[int, float] = {}
    for train_len, batches in val_sets.items():
        vals = []
        for batch, sep in batches:
            with attach_oracle_beta_hooks(
                model, schedule, train_len=sep, apply_to_test=apply_to_test
            ):
                loss = compute_batch_loss(
                    model, config, batch, sep, device, autocast_dtype, use_autocast
                )
            if torch.isfinite(loss):
                vals.append(float(loss.item()))
        results[train_len] = float(np.mean(vals)) if vals else float("nan")
    return results


def format_eval_row(label: str, res: dict[int, float]) -> str:
    parts = [f"N={k}:{v:.4f}" for k, v in sorted(res.items())]
    mean_v = float(np.mean(list(res.values())))
    return f"  {label:22s} | " + " | ".join(parts) + f" | mean={mean_v:.4f}"


def resolve_default_model_dir() -> str:
    raise ValueError("Please pass --model_dir pointing to a DeltaNet checkpoint directory.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Oracle B beta-schedule optimizer.")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint.pt")
    parser.add_argument(
        "--mode",
        type=str,
        default="parametric",
        choices=["parametric", "logit_shift_table", "replace_table"],
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--train_lens", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    parser.add_argument("--eval_lens", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--n_test", type=int, default=128)
    parser.add_argument("--min_features", type=int, default=2)
    parser.add_argument("--max_features", type=int, default=20)
    parser.add_argument("--smoothness_weight", type=float, default=1e-2)
    parser.add_argument("--t_start", type=int, default=0)
    parser.add_argument("--init_tau", type=float, default=256.0)
    parser.add_argument("--init_alpha", type=float, default=0.5)
    parser.add_argument("--apply_to_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="workbench/long_context/outputs/oracle_beta")
    args = parser.parse_args()

    model_dir = args.model_dir or resolve_default_model_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast = device.type == "cuda"
    autocast_dtype = (
        torch.bfloat16 if use_autocast and torch.cuda.is_bf16_supported() else torch.float16
    )

    out_dir = Path(args.output_dir) / (
        f"{args.mode}_tstart{args.t_start}_tau{int(args.init_tau)}_max{max(args.train_lens)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} (autocast={use_autocast}, dtype={autocast_dtype})", flush=True)
    print(f"Loading checkpoint from: {model_dir}", flush=True)

    loaded_models, loaded_configs = load_models_for_benchmark(
        {"deltanet": {"base_path": model_dir, "checkpoint_name": args.checkpoint_name}},
        device=str(device),
    )
    model = loaded_models["deltanet"]
    config = loaded_configs["deltanet"]

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    dn_layers = find_deltanet_layers(model)
    num_layers = len(dn_layers)
    num_heads = int(dn_layers[0][1].b_proj.out_features)
    print(f"Found {num_layers} DeltaNet layers x {num_heads} heads.", flush=True)

    get_batch = create_prior_get_batch(config)

    print("Generating fixed synthetic validation batches...", flush=True)
    val_sets = build_fixed_val_sets(
        get_batch=get_batch,
        eval_lens=args.eval_lens,
        eval_batches=args.eval_batches,
        batch_size=args.batch_size,
        n_test=args.n_test,
        min_features=args.min_features,
        max_features=args.max_features,
        seed=args.seed + 10_000,
    )

    print("\n=== Paired Synthetic Validation (Before Optimization) ===", flush=True)
    base_eval = evaluate_schedule(
        model, config, val_sets, None, device, autocast_dtype, use_autocast, args.apply_to_test
    )
    print(format_eval_row("baseline (none)", base_eval), flush=True)

    online_inv_256 = OracleBetaSchedule.make_online_inverse(num_layers, num_heads, t0=256.0).to(device)
    inv_256_eval = evaluate_schedule(
        model, config, val_sets, online_inv_256, device, autocast_dtype, use_autocast, args.apply_to_test
    )
    print(format_eval_row("online_inv (t0=256)", inv_256_eval), flush=True)

    online_inv_1k = OracleBetaSchedule.make_online_inverse(num_layers, num_heads, t0=1000.0).to(device)
    inv_1k_eval = evaluate_schedule(
        model, config, val_sets, online_inv_1k, device, autocast_dtype, use_autocast, args.apply_to_test
    )
    print(format_eval_row("online_inv (t0=1000)", inv_1k_eval), flush=True)

    max_len = max(max(args.train_lens), max(args.eval_lens)) + args.n_test
    schedule = OracleBetaSchedule(
        num_layers=num_layers,
        num_heads=num_heads,
        mode=args.mode,
        max_len=max_len,
        t_start=args.t_start,
        init_tau=args.init_tau,
        init_alpha=args.init_alpha,
    ).to(device)

    init_eval = evaluate_schedule(
        model, config, val_sets, schedule, device, autocast_dtype, use_autocast, args.apply_to_test
    )
    print(format_eval_row(f"{args.mode} (init)", init_eval), flush=True)

    optimizer = torch.optim.AdamW(schedule.parameters(), lr=args.lr, weight_decay=0.0)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.steps, 1), eta_min=args.lr * 0.05
    )

    seed_everything(args.seed)
    best_mean = float("inf")
    best_eval = init_eval
    t0_wall = time.time()

    print(
        f"\n=== Optimizing OracleBetaSchedule ({args.mode}) for {args.steps} steps "
        f"(bs={args.batch_size} x accum={args.grad_accum}) ===",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_nll = 0.0
        valid_micro = 0
        debug_log: list[dict[str, Any]] | None = [] if step == 1 else None

        for acc_idx in range(args.grad_accum):
            train_len = args.train_lens[(step * args.grad_accum + acc_idx) % len(args.train_lens)]
            nf = random.randint(args.min_features, args.max_features)
            batch = sample_prior_batch(
                get_batch=get_batch,
                batch_size=args.batch_size,
                train_len=train_len,
                n_test=args.n_test,
                num_features=nf,
            )
            with attach_oracle_beta_hooks(
                model,
                schedule,
                train_len=train_len,
                apply_to_test=args.apply_to_test,
                debug_log=debug_log if acc_idx == 0 else None,
            ):
                nll = compute_batch_loss(
                    model, config, batch, train_len, device, autocast_dtype, use_autocast
                )

            if torch.isfinite(nll):
                reg = schedule.smoothness_penalty() * args.smoothness_weight
                total_loss = (nll + reg) / args.grad_accum
                total_loss.backward()
                step_nll += float(nll.item())
                valid_micro += 1
                del reg, total_loss
            del batch, nll

        if step == 1:
            print(f"  [Hook sanity check] Layer 0 b_proj calls: {debug_log}", flush=True)
            grad_norms = {
                name: float(p.grad.norm().item()) if p.grad is not None else 0.0
                for name, p in schedule.named_parameters()
            }
            print(f"  [Grad sanity check] {grad_norms}", flush=True)
            if all(v == 0.0 for v in grad_norms.values()):
                raise RuntimeError("Zero gradients reached OracleBetaSchedule on step 1!")

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(schedule.parameters(), max_norm=1.0)
            optimizer.step()
        lr_sched.step()

        if step % 10 == 0 or step == 1:
            elapsed = time.time() - t0_wall
            mean_train = step_nll / max(valid_micro, 1)
            extra = ""
            if args.mode == "parametric":
                tau, alpha = schedule.get_parametric_values()
                extra = (
                    f" | tau=[{tau.min():.0f}, med={tau.median():.0f}, {tau.max():.0f}]"
                    f" | alpha=[{alpha.min():.2f}, med={alpha.median():.2f}, {alpha.max():.2f}]"
                )
            print(
                f"step {step:4d}/{args.steps} | train_nll={mean_train:.4f} | "
                f"lr={lr_sched.get_last_lr()[0]:.2e} | {elapsed:.1f}s{extra}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            cur_eval = evaluate_schedule(
                model, config, val_sets, schedule, device, autocast_dtype, use_autocast, args.apply_to_test
            )
            cur_mean = float(np.mean(list(cur_eval.values())))
            print(format_eval_row(f"step {step} eval", cur_eval), flush=True)
            if cur_mean < best_mean:
                best_mean = cur_mean
                best_eval = cur_eval
                torch.save(
                    {
                        "schedule_config": schedule.config_dict(),
                        "state_dict": schedule.state_dict(),
                        "step": step,
                        "eval_results": cur_eval,
                        "baseline_eval": base_eval,
                        "online_inverse_256_eval": inv_256_eval,
                        "online_inverse_1000_eval": inv_1k_eval,
                        "model_dir": model_dir,
                    },
                    out_dir / "best_schedule.pt",
                )

    torch.save(
        {
            "schedule_config": schedule.config_dict(),
            "state_dict": schedule.state_dict(),
            "step": args.steps,
            "eval_results": best_eval,
            "baseline_eval": base_eval,
            "online_inverse_256_eval": inv_256_eval,
            "online_inverse_1000_eval": inv_1k_eval,
            "model_dir": model_dir,
        },
        out_dir / "final_schedule.pt",
    )

    best_ckpt = out_dir / "best_schedule.pt"
    if best_ckpt.exists():
        schedule.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])

    base_positions = [0, 10, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, max(args.eval_lens) - 1]
    if args.mode == "parametric":
        sample_positions = sorted(set(base_positions + [10000, 50000, 100000]))
    else:
        sample_positions = sorted(set(p for p in base_positions if p < max_len))

    curve_rows = schedule.export_schedule_table(sample_positions)
    with open(out_dir / "beta_curves.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    print("\n=== Final Paired Summary ===", flush=True)
    print(format_eval_row("baseline (none)", base_eval), flush=True)
    print(format_eval_row("online_inv (t0=256)", inv_256_eval), flush=True)
    print(format_eval_row("online_inv (t0=1000)", inv_1k_eval), flush=True)
    print(format_eval_row(f"best {args.mode}", best_eval), flush=True)
    print(f"Saved artifacts to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
