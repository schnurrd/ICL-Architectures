#!/usr/bin/env python3
"""Section 6: 5-rep warm-started 12-layer hidden-state oracle decomposition at N=128k."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import fla.layers.delta_net as deltanet_layer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pfns.experiments.model_benchmarks.evaluation import evaluate_models_over_seqlens
from pfns.experiments.model_benchmarks.models import load_models_for_benchmark
from pfns.experiments.model_benchmarks.oracle_hidden_state_baseline import (
    OracleHiddenStateBaseline,
    OracleHiddenStateConfig,
)
from workbench.oracle_beta import configure_online_inverse


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seqlen", type=int, default=128000)
    parser.add_argument("--num-repetitions", type=int, default=5)
    parser.add_argument("--t0", type=int, default=256)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--selection-fraction", type=float, default=0.05)
    parser.add_argument("--query-batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir).expanduser().resolve()
    spec = {"base_path": str(ckpt_path.parent), "checkpoint_name": f"{ckpt_path.name}/checkpoint.pt"}
    seqlens = [args.seqlen]

    # 1. OnlineInv reference
    models_base, configs_base = load_models_for_benchmark({"online_inv_256": spec}, device="cuda")
    configure_online_inverse(models_base["online_inv_256"], t0=args.t0)

    res_inv = evaluate_models_over_seqlens(
        models=models_base,
        configs=configs_base,
        seqlen_list=seqlens,
        num_features=10,
        num_classes=5,
        number_of_test_samples=100,
        number_of_repetitions=args.num_repetitions,
        autocast_models={"online_inv_256": torch.bfloat16},
        device="cuda",
        data_generation_seed=args.seed,
    )

    # 2. Warm-started OracleHiddenStateBaseline
    models_o, configs_o = load_models_for_benchmark({"oracle_warm": spec}, device="cuda")
    base_o = configure_online_inverse(models_o["oracle_warm"], t0=args.t0)

    oracle_cfg = OracleHiddenStateConfig(
        num_epochs=args.num_epochs,
        lr=args.lr,
        weight_decay=0.0,
        patience=args.num_epochs,
        selection_fraction=args.selection_fraction,
        query_batch_size=args.query_batch_size,
        random_init_hidden_state=False,
        verbose=False,
    )
    oracle = OracleHiddenStateBaseline(base_model=base_o, optimization_config=oracle_cfg)

    orig_chunk = deltanet_layer.chunk_delta_rule
    cur_kv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    cur_sinv: list[torch.Tensor] = []
    per_rep_layers: list[list[dict]] = []

    def _capture_chunk(*a, **kw):
        out, st = orig_chunk(*a, **kw)
        k_in = a[1] if len(a) > 1 else kw["k"]
        v_in = a[2] if len(a) > 2 else kw["v"]
        if st is not None and k_in.shape[1] == args.seqlen and len(cur_kv) < 12:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                kf = k_in.float()
                if kw.get("use_qk_l2norm_in_kernel", False):
                    kf = F.normalize(kf, p=2, dim=-1)
                vf = v_in.float()
                kh = kf.permute(0, 2, 1, 3)
                vh = vf.permute(0, 2, 1, 3)
                T = float(kh.shape[2])
                sig_k = torch.matmul(kh.transpose(-1, -2), kh) / T
                sig_kv = torch.matmul(kh.transpose(-1, -2), vh) / T
                v_pow = (vh ** 2).sum(dim=-1).mean(dim=-1)
                cur_kv.append((sig_k.cpu(), sig_kv.cpu(), v_pow.cpu()))
                cur_sinv.append(st.detach().float().cpu())
        return out, st

    orig_oracle_fit = oracle.incontext_fit

    def _capture_oracle_fit(*a, **kw):
        cur_kv.clear()
        cur_sinv.clear()
        state = orig_oracle_fit(*a, **kw)
        if len(cur_kv) == 12:
            rep_rows = []
            for li, layer in enumerate(state.backbone_state["cache_params"].layers):
                si = cur_sinv[li]
                so = layer.state["recurrent_state"].detach().float().cpu()
                ds = so - si
                sig_k, sig_kv, v_pow = [t.float() for t in cur_kv[li]]

                ni = si.norm(dim=(-2, -1)).mean().item()
                no = so.norm(dim=(-2, -1)).mean().item()
                rel = (ds.norm(dim=(-2, -1)) / si.norm(dim=(-2, -1)).clamp(min=1e-8)).mean().item()
                cos = F.cosine_similarity(si.flatten(start_dim=2), so.flatten(start_dim=2), dim=-1).mean().item()

                _, evecs = torch.linalg.eigh(sig_k)
                proj = torch.matmul(evecs.transpose(-1, -2), ds)
                e_per_dir = (proj ** 2).sum(dim=-1)
                e_tot = e_per_dir.sum(dim=-1).clamp(min=1e-12)
                top5_frac = (e_per_dir[..., -5:].sum(dim=-1) / e_tot).mean().item() * 100.0
                tail_frac = 100.0 - top5_frac

                def _mse(S):
                    t1 = (S * torch.matmul(sig_k, S)).sum(dim=(-2, -1))
                    t2 = 2.0 * (S * sig_kv).sum(dim=(-2, -1))
                    return (t1 - t2 + v_pow).mean().item()

                mse_i = _mse(si)
                mse_o = _mse(so)
                dmse_pct = 100.0 * (mse_o - mse_i) / max(abs(mse_i), 1e-8)
                rep_rows.append(
                    dict(
                        layer=li, s_inv=ni, s_orc=no, rel_ds=rel, cos=cos,
                        ds_top5=top5_frac, ds_tail=tail_frac,
                        mse_inv=mse_i, mse_orc=mse_o, dmse_pct=dmse_pct,
                    )
                )
            per_rep_layers.append(rep_rows)
        return state

    oracle.incontext_fit = _capture_oracle_fit
    deltanet_layer.chunk_delta_rule = _capture_chunk
    try:
        res_orc = evaluate_models_over_seqlens(
            models={"oracle_warm": oracle},
            configs=configs_o,
            seqlen_list=seqlens,
            num_features=10,
            num_classes=5,
            number_of_test_samples=100,
            number_of_repetitions=args.num_repetitions,
            autocast_models={"oracle_warm": torch.bfloat16},
            device="cuda",
            data_generation_seed=args.seed,
        )
    finally:
        deltanet_layer.chunk_delta_rule = orig_chunk

    mt_i = res_inv["metric_table"]["online_inv_256"]
    mt_o = res_orc["metric_table"]["oracle_warm"]
    sk = str(args.seqlen) if str(args.seqlen) in mt_i["roc_auc"] else args.seqlen
    se = lambda x: float(np.nanstd(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0

    print(f"\n=== OnlineInv vs Warm-Started Oracle at N={args.seqlen} ({args.num_repetitions} reps) ===")
    e2e = {"online_inv": {}, "oracle": {}}
    for m in ["roc_auc", "ce", "acc"]:
        vi, vo = np.array(mt_i[m][sk], dtype=float), np.array(mt_o[m][sk], dtype=float)
        dv = vo - vi
        e2e["online_inv"][m] = [float(vi.mean()), se(vi)]
        e2e["oracle"][m] = [float(vo.mean()), se(vo)]
        print(f"  {m:<7} | Inv={vi.mean():.4f}±{se(vi):.4f}  Orc={vo.mean():.4f}±{se(vo):.4f}  Delta={dv.mean():+.4f}±{se(dv):.4f}")

    summary_layers = []
    print(f"\n=== Per-Layer Decomposition at N={args.seqlen} (mean ± SE over {len(per_rep_layers)} reps) ===")
    print(f"{'L':>2} | {'||S_inv||':>10} | {'||S_orc||':>10} | {'||dS||/||S||':>12} | {'CosSim':>11} | {'dS_tail%':>10} | {'MSE_inv':>11} | {'MSE_orc':>11} | {'dMSE%':>12}")
    print("-" * 112)
    for li in range(12):
        row = {"layer": li}
        for key in ["s_inv", "s_orc", "rel_ds", "cos", "ds_top5", "ds_tail", "mse_inv", "mse_orc", "dmse_pct"]:
            vals = np.array([r[li][key] for r in per_rep_layers], dtype=float)
            row[f"{key}_mean"] = float(vals.mean())
            row[f"{key}_se"] = se(vals)
        summary_layers.append(row)
        print(
            f"{li:>2d} | {row['s_inv_mean']:5.2f}±{row['s_inv_se']:4.2f} | "
            f"{row['s_orc_mean']:5.2f}±{row['s_orc_se']:4.2f} | "
            f"{row['rel_ds_mean']:6.3f}±{row['rel_ds_se']:5.3f} | "
            f"{row['cos_mean']:5.3f}±{row['cos_se']:5.3f} | "
            f"{row['ds_tail_mean']:5.1f}±{row['ds_tail_se']:4.1f}% | "
            f"{row['mse_inv_mean']:5.3f}±{row['mse_inv_se']:5.3f} | "
            f"{row['mse_orc_mean']:5.2f}±{row['mse_orc_se']:5.2f} | "
            f"{row['dmse_pct_mean']:+7.0f}±{row['dmse_pct_se']:4.0f}%"
        )

    per_layer_compact = {
        "layers": list(range(12)),
        "s_inv_norm_mean": [r["s_inv_mean"] for r in summary_layers],
        "s_inv_norm_se": [r["s_inv_se"] for r in summary_layers],
        "s_orc_norm_mean": [r["s_orc_mean"] for r in summary_layers],
        "s_orc_norm_se": [r["s_orc_se"] for r in summary_layers],
        "mse_inv_mean": [r["mse_inv_mean"] for r in summary_layers],
        "mse_inv_se": [r["mse_inv_se"] for r in summary_layers],
        "mse_orc_mean": [r["mse_orc_mean"] for r in summary_layers],
        "mse_orc_se": [r["mse_orc_se"] for r in summary_layers],
        "tail_energy_pct_mean": [r["ds_tail_mean"] for r in summary_layers],
        "tail_energy_pct_se": [r["ds_tail_se"] for r in summary_layers],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(
            {
                "N": args.seqlen,
                "n_reps": args.num_repetitions,
                "end_to_end": e2e,
                "per_layer": per_layer_compact,
                "metrics": {"online_inv_256": mt_i, "oracle_warm": mt_o},
                "per_rep_layers": per_rep_layers,
                "summary_layers": summary_layers,
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved to {args.out_json}")


if __name__ == "__main__":
    main()
