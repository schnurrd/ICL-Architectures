#!/usr/bin/env python3
"""Section 5: Floored-ridge RLS gamma & test_beta sweeps on synthetic prior (N in {500, 4k, 128k})."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import fla.layers.delta_net as deltanet_layer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pfns.experiments.model_benchmarks.evaluation import evaluate_models_over_seqlens
from pfns.experiments.model_benchmarks.models import load_models_for_benchmark
from workbench.oracle_beta import configure_online_inverse
from workbench.rls_deltanet import patch_deltanet_rls


SUITES = {
    "gamma": [
        ("rls_linear_l2_g0", dict(lam=2.0, gamma=0.0, norm_lam=False, test_beta="orig")),
        ("rls_linear_l2_g0.002", dict(lam=2.0, gamma=0.002, norm_lam=False, test_beta="orig")),
        ("rls_linear_l2_g0.01", dict(lam=2.0, gamma=0.01, norm_lam=False, test_beta="orig")),
        ("rls_linear_l2_g0.05", dict(lam=2.0, gamma=0.05, norm_lam=False, test_beta="orig")),
    ],
    "tb0": [
        ("rls_g0.01_tb_orig", dict(lam=2.0, gamma=0.01, norm_lam=False, test_beta="orig")),
        ("rls_g0.01_tb_zero", dict(lam=2.0, gamma=0.01, norm_lam=False, test_beta="zero")),
        ("rls_g0.005_tb_zero", dict(lam=2.0, gamma=0.005, norm_lam=False, test_beta="zero")),
        ("rls_g0.01_nlam2_tb0", dict(lam=2.0, gamma=0.01, norm_lam=True, test_beta="zero")),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--suite", choices=("gamma", "tb0"), default="gamma")
    parser.add_argument("--t0", type=int, default=256)
    parser.add_argument("--num-repetitions", type=int, default=5)
    parser.add_argument("--num-test-samples", type=int, default=100)
    parser.add_argument("--seqlens", type=int, nargs="+", default=[500, 4000, 128000])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir).expanduser().resolve()
    spec = {"base_path": str(ckpt_path.parent), "checkpoint_name": f"{ckpt_path.name}/checkpoint.pt"}

    orig_chunk = deltanet_layer.chunk_delta_rule
    all_results: dict = {}
    all_diags: dict = {}

    # 1. OnlineInv reference
    models, configs = load_models_for_benchmark({"online_inv_256": spec}, device="cuda")
    configure_online_inverse(models["online_inv_256"], t0=args.t0)
    inv_diag: dict[int, list[tuple[float, float]]] = {}

    def _log_inv(*a, **kw):
        out, st = orig_chunk(*a, **kw)
        if st is not None and kw.get("initial_state", None) is None:
            T = a[1].shape[1] if len(a) > 1 else kw["k"].shape[1]
            inv_diag.setdefault(T, []).append((st.float().norm(dim=(-2, -1)).mean().item(), 0.0))
        return out, st

    deltanet_layer.chunk_delta_rule = _log_inv
    try:
        res_inv = evaluate_models_over_seqlens(
            models=models,
            configs=configs,
            seqlen_list=args.seqlens,
            num_features=10,
            num_classes=5,
            number_of_test_samples=args.num_test_samples,
            number_of_repetitions=args.num_repetitions,
            autocast_models={"online_inv_256": torch.bfloat16},
            device="cuda",
            data_generation_seed=args.seed,
        )
    finally:
        deltanet_layer.chunk_delta_rule = orig_chunk

    all_results["online_inv_256"] = res_inv["metric_table"]["online_inv_256"]
    all_diags["online_inv_256"] = {
        str(k): {"snorm": float(np.mean([x[0] for x in v])), "cond": 0.0}
        for k, v in inv_diag.items()
    }

    # 2. Selected RLS suite
    for name, cfg_kw in SUITES[args.suite]:
        models, configs = load_models_for_benchmark({name: spec}, device="cuda")
        models[name].transformer_layers.deltanet_beta_decay = "none"
        diag_log: dict[int, list[tuple[float, float]]] = {}

        with patch_deltanet_rls(chunk_size=256, weight_mode="linear", diag_log=diag_log, **cfg_kw):
            res_rls = evaluate_models_over_seqlens(
                models=models,
                configs=configs,
                seqlen_list=args.seqlens,
                num_features=10,
                num_classes=5,
                number_of_test_samples=args.num_test_samples,
                number_of_repetitions=args.num_repetitions,
                autocast_models={name: torch.bfloat16},
                device="cuda",
                data_generation_seed=args.seed,
            )
        all_results[name] = res_rls["metric_table"][name]
        all_diags[name] = {
            str(k): {
                "snorm": float(np.mean([x[0] for x in v])),
                "cond": float(np.mean([x[1] for x in v])),
            }
            for k, v in diag_log.items()
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"metrics": all_results, "diags": all_diags}, indent=2, default=str))

    names = list(all_results.keys())
    print("\nSummary (AUC / CE / Acc | ||S||_F, cond(G)):")
    for s in args.seqlens:
        s_key = str(s) if str(s) in all_results[names[0]]["roc_auc"] else s
        print(f"\nN = {s}")
        for n in names:
            auc = float(np.nanmean(all_results[n]["roc_auc"][s_key]))
            ce = float(np.nanmean(all_results[n]["ce"][s_key]))
            acc = float(np.nanmean(all_results[n]["acc"][s_key]))
            d = all_diags.get(n, {}).get(str(s), {})
            dinfo = f" | ||S||_F={d.get('snorm', 0.0):5.2f}, cond={d.get('cond', 0.0):6.1f}" if d else ""
            print(f"  {n:<22} AUC={auc:.4f}  CE={ce:.4f}  Acc={acc:.4f}{dinfo}")


if __name__ == "__main__":
    main()
