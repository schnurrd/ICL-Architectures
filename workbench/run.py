#!/usr/bin/env python3
"""Minimal CLI to evaluate frozen checkpoints on OpenML/TabArena."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RESULTS_CSV = Path(__file__).resolve().parent / "results" / "real_world.csv"
ORACLE_STATE_CONFIG = {
    "oracle_num_epochs": 400,
    "oracle_lr": 3e-3,
    "oracle_weight_decay": 1e-5,
    "oracle_patience": 20,
    "oracle_query_batch_size": 4000,
    "oracle_selection_fraction": 0.1,
}


def _resolve_checkpoint(spec: str) -> Path:
    path = Path(spec).expanduser()
    if path.is_file():
        return path.resolve()
    if path.is_dir() and (path / "checkpoint.pt").is_file():
        return (path / "checkpoint.pt").resolve()
    raise FileNotFoundError(f"Checkpoint not found: {spec!r}")


def _append_dedup_csv(
    df_new: pd.DataFrame, csv_path: Path, *, key_cols: list[str], overwrite: bool = False
) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True) if csv_path.exists() else df_new.copy()
    combined = combined.drop_duplicates(subset=key_cols, keep="last" if overwrite else "first")
    combined.to_csv(csv_path, index=False)
    return combined


def _summarize_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    per_ds = df.groupby("dataset", as_index=False).agg(
        roc_auc=("roc_auc", "mean"),
        accuracy=("accuracy", "mean"),
        log_loss=("log_loss", "mean"),
        ece=("ece", "mean"),
        fit_time=("fit_time", "mean"),
        predict_time=("predict_time", "mean"),
    )
    per_ds["total_time"] = per_ds["fit_time"].fillna(0.0) + per_ds["predict_time"]
    return {
        "n_datasets": int(per_ds["dataset"].nunique()),
        "roc_auc": float(per_ds["roc_auc"].mean()),
        "log_loss": float(per_ds["log_loss"].mean()),
        "ece": float(per_ds["ece"].mean()),
        "accuracy": float(per_ds["accuracy"].mean()),
        "med_time_s": float(per_ds["total_time"].median()),
    }


def _log_to_wandb(
    df: pd.DataFrame, *, args: argparse.Namespace, label: str, ckpt: Path, bench_name: str
) -> None:
    import wandb

    config = {
        "method": args.method,
        "benchmark": bench_name,
        "checkpoint": str(ckpt),
        "max_samples": list(args.max_samples),
        "n_splits": args.n_splits,
        "n_ensemble": args.n_ensemble,
        "seed": args.seed,
    }
    if args.method == "local_cells":
        config.update({"cell_size": args.cell_size, "n_grids": args.n_grids, "alpha": args.alpha})
    elif args.method == "oracle_state":
        config.update({**ORACLE_STATE_CONFIG, "warm_start_online_inv": args.warm_start_online_inv, "t0": args.t0})
    elif args.method == "online_inv":
        config.update({"t0": args.t0})
    elif args.method == "oracle_beta":
        config.update({
            "beta_schedule_ckpt": str(args.beta_schedule_ckpt) if args.beta_schedule_ckpt else None,
            "beta_t_start": args.beta_t_start,
            "beta_tau": args.beta_tau,
            "beta_alpha": args.beta_alpha,
        })
    elif args.method == "rls":
        config.update({
            "rls_lam": args.rls_lam,
            "rls_gamma": args.rls_gamma,
            "rls_norm_lam": args.rls_norm_lam,
            "rls_test_beta": args.rls_test_beta,
            "rls_weight_mode": args.rls_weight_mode,
            "rls_chunk_size": args.rls_chunk_size,
        })

    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=label, config=config)
    try:
        if len(args.max_samples) > 1:
            wandb.define_metric("max_samples")
            wandb.define_metric("scaling/*", step_metric="max_samples")
            for n_samples, sub in df.groupby("max_samples", sort=True):
                run.log({"max_samples": int(n_samples), **{f"scaling/{k}": v for k, v in _summarize_metrics(sub).items()}})
            run.log({"per_split": wandb.Table(dataframe=df)})
        else:
            run.log({**_summarize_metrics(df), "per_split": wandb.Table(dataframe=df)})
    finally:
        run.finish()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a frozen checkpoint on OpenML/TabArena and log per-split CSV results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint.pt or its directory.")
    p.add_argument(
        "--method",
        choices=("baseline", "local_cells", "oracle_state", "online_inv", "oracle_beta", "rls"),
        default="baseline",
    )
    p.add_argument("--name", type=str, default=None, help="Model label stored in CSV and W&B.")
    p.add_argument("--benchmark", type=str, default="tabarena_full", help="Upstream PFNs benchmark name.")
    p.add_argument("--dataset-ids", type=int, nargs="+", default=None, help="Explicit OpenML dataset IDs.")
    p.add_argument("--max-datasets", type=int, default=None, help="Limit number of datasets.")
    p.add_argument("--max-samples", type=int, nargs="+", default=[1_000_000], help="One or more table row caps (multiple values log scaling curves).")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-ensemble", type=int, default=10)
    # local_cells options
    p.add_argument("--cell-size", type=int, default=2048, help="Target k-means cell size (local_cells).")
    p.add_argument("--n-grids", type=int, default=4, help="Number of shifted k-means grids (local_cells).")
    p.add_argument("--alpha", type=float, default=0.7, help="Blend weight on local_cells prediction.")
    # online_inv / oracle_state warm-start options
    p.add_argument("--t0", type=int, default=256, help="Scale t0 for online_inv (and oracle_state warm-start).")
    p.add_argument(
        "--warm-start-online-inv",
        action="store_true",
        help="Initialize oracle_state from online_inverse(t0) hidden state instead of unattenuated baseline.",
    )
    # oracle_beta options
    p.add_argument("--beta-schedule-ckpt", type=Path, default=None, help="Trained OracleBetaSchedule checkpoint (best_schedule.pt).")
    p.add_argument("--beta-t-start", type=int, default=0, help="Decay start position for parametric oracle_beta (if no ckpt).")
    p.add_argument("--beta-tau", type=float, default=256.0, help="Uniform tau for parametric oracle_beta (if no ckpt).")
    p.add_argument("--beta-alpha", type=float, default=0.55, help="Uniform alpha for parametric oracle_beta (if no ckpt).")
    # rls options
    p.add_argument("--rls-lam", type=float, default=2.0, help="Initial ridge penalty lambda (rls).")
    p.add_argument("--rls-gamma", type=float, default=0.01, help="Floored ridge fraction gamma (rls).")
    p.add_argument("--rls-norm-lam", action="store_true", help="Scale initial lambda by per-head mean write weight (rls).")
    p.add_argument("--rls-test-beta", choices=("zero", "orig"), default="orig", help="Query-row write weight mode (rls).")
    p.add_argument("--rls-weight-mode", choices=("linear", "odds"), default="linear", help="Per-row RLS weight mapping.")
    p.add_argument("--rls-chunk-size", type=int, default=256, help="Chunk size for block Cholesky updates (rls).")
    # output & logging
    p.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    p.add_argument("--overwrite", action="store_true", help="Replace existing rows with matching keys.")
    p.add_argument("--wandb-project", type=str, default=None, help="Optional W&B project for remote logging (disabled if omitted).")
    p.add_argument("--wandb-entity", type=str, default=None, help="Optional W&B entity/team (defaults to WANDB_ENTITY or logged-in user).")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    from pfns.evaluation.evaluate import evaluate_on_openml
    from pfns.experiments.model_benchmarks.real_world_benchmarks import get_real_world_benchmark_dataset_ids
    from pfns.run_evaluation_cli import print_results_summary
    from pfns.scripts.tabpfn_interface import TabPFNClassifier
    from pfns.utils import get_default_device

    ckpt = _resolve_checkpoint(args.checkpoint)
    label = args.name or f"{ckpt.parent.name}:{args.method}"
    device = args.device or get_default_device()
    bench_name = "custom" if args.dataset_ids else args.benchmark
    dids = [int(d) for d in args.dataset_ids] if args.dataset_ids else get_real_world_benchmark_dataset_ids(args.benchmark)
    if args.max_datasets is not None:
        dids = dids[: args.max_datasets]

    print(f"Eval: label={label!r}, method={args.method}, benchmark={bench_name} ({len(dids)} datasets), device={device}")
    clf = TabPFNClassifier(
        base_path=str(ckpt.parent),
        model_string=ckpt.name,
        device=device,
        N_ensemble_configurations=args.n_ensemble,
        preprocess_transforms=["none", "power"],
        batch_size_inference=32,
        sample_order_permutation=True,
        seed=args.seed,
    )
    if args.method == "local_cells":
        from workbench.local_cells import LocalCellClassifier

        clf = LocalCellClassifier(
            clf,
            cell_size=args.cell_size,
            n_grids=args.n_grids,
            alpha=args.alpha,
            seed=args.seed,
        )
    elif args.method == "online_inv":
        from workbench.oracle_beta import configure_online_inverse

        configure_online_inverse(clf.model, t0=args.t0)
    elif args.method == "oracle_beta":
        from workbench.oracle_beta import build_oracle_beta_model

        clf.model = build_oracle_beta_model(
            clf.model,
            schedule_ckpt=args.beta_schedule_ckpt,
            t_start=args.beta_t_start,
            tau=args.beta_tau,
            alpha=args.beta_alpha,
        )
    elif args.method == "rls":
        from workbench.rls_deltanet import RLSDeltaNetModelWrapper

        clf.model = RLSDeltaNetModelWrapper(
            clf.model,
            lam=args.rls_lam,
            gamma=args.rls_gamma,
            norm_lam=args.rls_norm_lam,
            test_beta=args.rls_test_beta,
            chunk_size=args.rls_chunk_size,
            weight_mode=args.rls_weight_mode,
        )
    elif args.method == "oracle_state":
        from pfns.experiments.model_benchmarks.oracle_hidden_state_baseline import (
            build_oracle_hidden_state_baseline,
        )

        if args.warm_start_online_inv:
            from workbench.oracle_beta import configure_online_inverse

            configure_online_inverse(clf.model, t0=args.t0)

        clf.model = build_oracle_hidden_state_baseline(
            base_model=clf.model,
            base_config=clf.config,
            model_config={**ORACLE_STATE_CONFIG, "oracle_selection_seed": args.seed},
        )

    frames = []
    for max_samples in args.max_samples:
        part = evaluate_on_openml(
            models=[clf],
            model_names=[label],
            dataset_ids=dids,
            max_samples=max_samples,
            max_features=20,
            max_classes=10,
            n_splits=args.n_splits,
            random_state=args.seed,
        )
        if not part.empty:
            part["max_samples"] = max_samples
            frames.append(part)
    if not frames:
        print("No results were produced.")
        return

    df = pd.concat(frames, ignore_index=True)
    df["checkpoint"], df["method"], df["benchmark"] = str(ckpt), args.method, bench_name
    key_cols = ["model", "dataset", "split", "max_samples"] if len(args.max_samples) > 1 else ["model", "dataset", "split"]
    combined = _append_dedup_csv(df, args.results_csv, key_cols=key_cols, overwrite=args.overwrite)
    print(f"\nSaved {len(df)} rows to {args.results_csv} (total: {len(combined)}).")
    if len(args.max_samples) > 1:
        summary = pd.DataFrame({n: _summarize_metrics(sub) for n, sub in df.groupby("max_samples", sort=True)}).T
        print("\nSummary by max_samples:")
        print(summary.round(4).to_string())
    else:
        print_results_summary(combined)
    if args.wandb_project:
        _log_to_wandb(df, args=args, label=label, ckpt=ckpt, bench_name=bench_name)


if __name__ == "__main__":
    main()
