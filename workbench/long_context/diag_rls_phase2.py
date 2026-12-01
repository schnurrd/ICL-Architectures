#!/usr/bin/env python3
"""Section 5: 20-rep paired RLS vs OnlineInv Prior KL calibration and 12-layer state shift."""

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
from workbench.oracle_beta import configure_online_inverse
from workbench.rls_deltanet import chunked_rls_delta_rule


def _run_model(
    spec: dict,
    name: str,
    mode: str,
    *,
    seqlens: list[int],
    n_reps: int,
    t0: int,
    lam: float,
    gamma: float,
    seed: int,
):
    orig_chunk = deltanet_layer.chunk_delta_rule
    models, configs = load_models_for_benchmark({name: spec}, device="cuda")
    m = models[name]
    if mode == "online_inv":
        configure_online_inverse(m, t0=t0)
    else:
        m.transformer_layers.deltanet_beta_decay = "none"

    p_trains: list[np.ndarray] = []
    p_preds: list[np.ndarray] = []
    states_max: list[torch.Tensor] = []
    max_seqlen = max(seqlens)

    orig_fit = m.incontext_fit
    orig_predict = m.incontext_predict

    def _wrap_fit(*a, **kw):
        y = kw.get("y", a[1] if len(a) > 1 else None)
        if y is not None:
            yf = y.detach().reshape(-1).float().round().long()
            valid = yf[(yf >= 0) & (yf < 5)]
            counts = torch.bincount(valid, minlength=5).float().cpu()
            p_trains.append((counts / counts.sum().clamp(min=1.0)).numpy())
        return orig_fit(*a, **kw)

    def _wrap_predict(*a, **kw):
        out = orig_predict(*a, **kw)
        z = out.detach().float().reshape(-1, out.shape[-1])[:, :5]
        p_mean = F.softmax(z, dim=-1).mean(dim=0).cpu().numpy()
        p_preds.append(p_mean)
        return out

    m.incontext_fit = _wrap_fit
    m.incontext_predict = _wrap_predict

    def _wrapped_chunk(*a, **kw):
        if mode == "rls":
            out, st = chunked_rls_delta_rule(
                *a,
                lam=lam,
                gamma=gamma,
                norm_lam=True,
                test_beta="orig",
                chunk_size=256,
                weight_mode="linear",
                orig_chunk=orig_chunk,
                **kw,
            )
        else:
            out, st = orig_chunk(*a, **kw)

        k_in = a[1] if len(a) > 1 else kw["k"]
        if st is not None and k_in.shape[1] == max_seqlen and len(states_max) < 12:
            states_max.append(st.detach().float().cpu())
        return out, st

    deltanet_layer.chunk_delta_rule = _wrapped_chunk
    try:
        res = evaluate_models_over_seqlens(
            models=models,
            configs=configs,
            seqlen_list=seqlens,
            num_features=10,
            num_classes=5,
            number_of_test_samples=100,
            number_of_repetitions=n_reps,
            autocast_models={name: torch.bfloat16},
            device="cuda",
            data_generation_seed=seed,
        )
    finally:
        deltanet_layer.chunk_delta_rule = orig_chunk

    return res["metric_table"][name], p_trains, p_preds, states_max


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seqlens", type=int, nargs="+", default=[500, 4000, 128000])
    parser.add_argument("--num-repetitions", type=int, default=20)
    parser.add_argument("--t0", type=int, default=256)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir).expanduser().resolve()
    spec = {"base_path": str(ckpt_path.parent), "checkpoint_name": f"{ckpt_path.name}/checkpoint.pt"}

    mt_inv, ptr_inv, ppr_inv, st_inv = _run_model(
        spec, "online_inv_256", "online_inv",
        seqlens=args.seqlens, n_reps=args.num_repetitions, t0=args.t0,
        lam=args.lam, gamma=args.gamma, seed=args.seed,
    )
    mt_rls, ptr_rls, ppr_rls, st_rls = _run_model(
        spec, f"rls_g{args.gamma}", "rls",
        seqlens=args.seqlens, n_reps=args.num_repetitions, t0=args.t0,
        lam=args.lam, gamma=args.gamma, seed=args.seed,
    )

    se = lambda x: float(np.nanstd(x, ddof=1) / np.sqrt(np.sum(~np.isnan(x))))
    prior_kl_inv, prior_kl_rls, delta_ce, delta_ce_se = [], [], [], []

    print(f"\n=== Paired Comparison ({args.num_repetitions} repetitions) ===")
    for si, s in enumerate(args.seqlens):
        sk = str(s) if str(s) in mt_inv["roc_auc"] else s
        auc_i, auc_r = np.array(mt_inv["roc_auc"][sk]), np.array(mt_rls["roc_auc"][sk])
        ce_i, ce_r = np.array(mt_inv["ce"][sk]), np.array(mt_rls["ce"][sk])
        acc_i, acc_r = np.array(mt_inv["acc"][sk]), np.array(mt_rls["acc"][sk])
        d_auc, d_ce, d_acc = auc_r - auc_i, ce_r - ce_i, acc_r - acc_i

        kl_i, kl_r, tv_i, tv_r = [], [], [], []
        for r in range(args.num_repetitions):
            idx = r * len(args.seqlens) + si
            pt = np.clip(ptr_inv[idx], 1e-6, 1.0)
            pi = np.clip(ppr_inv[idx], 1e-6, 1.0)
            pr = np.clip(ppr_rls[idx], 1e-6, 1.0)
            kl_i.append(float(np.sum(pt * np.log(pt / pi))))
            kl_r.append(float(np.sum(pt * np.log(pt / pr))))
            tv_i.append(float(0.5 * np.sum(np.abs(pt - pi))))
            tv_r.append(float(0.5 * np.sum(np.abs(pt - pr))))

        prior_kl_inv.append(float(np.mean(kl_i)))
        prior_kl_rls.append(float(np.mean(kl_r)))
        delta_ce.append(float(np.nanmean(d_ce)))
        delta_ce_se.append(se(d_ce))

        print(f"\nN = {s}")
        print(f"  AUC | Inv={np.nanmean(auc_i):.4f}  RLS={np.nanmean(auc_r):.4f} | dAUC={np.nanmean(d_auc):+.4f}±{se(d_auc):.4f} | RLS wins {int(np.sum(d_auc > 0))}/{args.num_repetitions}")
        print(f"  CE  | Inv={np.nanmean(ce_i):.4f}  RLS={np.nanmean(ce_r):.4f} | dCE ={np.nanmean(d_ce):+.4f}±{se(d_ce):.4f} | RLS wins {int(np.sum(d_ce < 0))}/{args.num_repetitions}")
        print(f"  Acc | Inv={np.nanmean(acc_i):.4f}  RLS={np.nanmean(acc_r):.4f} | dAcc={np.nanmean(d_acc):+.4f}±{se(d_acc):.4f} | RLS wins {int(np.sum(d_acc > 0))}/{args.num_repetitions}")
        print(f"  Prior KL | Inv={np.mean(kl_i):.4f}  RLS={np.mean(kl_r):.4f} | TV: Inv={np.mean(tv_i):.4f}  RLS={np.mean(tv_r):.4f}")

    norm_ratios, cos_sims = [], []
    print(f"\n=== Per-Layer State Diff at N={max(args.seqlens)} (Rep 0) ===")
    print(f"{'L':>2} | {'||S_inv||_F':>11} | {'||S_rls||_F':>11} | {'Ratio':>6} | {'CosSim':>7}")
    print("-" * 49)
    for li in range(min(len(st_inv), len(st_rls))):
        a, b = st_inv[li], st_rls[li]
        na = a.norm(dim=(-2, -1)).mean().item()
        nb = b.norm(dim=(-2, -1)).mean().item()
        cos = F.cosine_similarity(a.flatten(start_dim=2), b.flatten(start_dim=2), dim=-1).mean().item()
        norm_ratios.append(round(nb / max(na, 1e-8), 4))
        cos_sims.append(round(cos, 4))
        print(f"{li:>2d} | {na:11.3f} | {nb:11.3f} | {nb / max(na, 1e-8):6.2f} | {cos:7.3f}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        labels = [f"{s // 1000}k" if s >= 1000 and s % 1000 == 0 else str(s) for s in args.seqlens]
        payload = {
            "description": f"{args.num_repetitions}-rep paired RLS (gamma={args.gamma}) vs OnlineInv (t0={args.t0})",
            "seqlen_labels": labels,
            "prior_kl_online_inv": prior_kl_inv,
            "prior_kl_rls_g001": prior_kl_rls,
            "delta_ce_rls_minus_inv": delta_ce,
            "delta_ce_se": delta_ce_se,
            "layer_state_shift_128k_rep0": {
                "layers": list(range(len(norm_ratios))),
                "norm_ratio_rls_over_inv": norm_ratios,
                "cosine_sim_rls_inv": cos_sims,
            },
        }
        args.out_json.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved summary to {args.out_json}")


if __name__ == "__main__":
    main()
