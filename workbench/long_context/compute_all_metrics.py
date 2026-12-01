#!/usr/bin/env python3
"""
Reproduce all numerical tables, paired statistical comparisons, spectral-filter
calculations, and layer-depth correlations reported in:
    "Long-Context Failure Modes of DeltaNet for Tabular In-Context Learning"

Usage:
    python analysis/compute_all_metrics.py --results-dir results --out outputs/metrics_summary.json
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def se(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def analyze_real_world(results_dir: Path) -> dict:
    summary = {}
    print("\n=== SECTION 2: REAL-WORLD BENCHMARKS (OpenCC & TabArena) ===")
    for fn in [
        "deltanet_low_20ep_opencc.csv",
        "deltanet_low_20ep_opencc_n4000.csv",
        "deltanet_low_20ep_tabarena_full_n1000.csv",
        "deltanet_low_20ep_tabarena_full.csv",
    ]:
        df = pd.read_csv(results_dir / fn)
        ds = df.groupby("dataset")[["accuracy", "roc_auc", "log_loss", "ece", "dataset_num_rows"]].mean()
        summary[fn] = {
            "n_datasets": int(len(ds)),
            "accuracy": float(ds["accuracy"].mean()),
            "roc_auc": float(ds["roc_auc"].mean()),
            "log_loss": float(ds["log_loss"].mean()),
            "ece": float(ds["ece"].mean()),
        }
        print(
            f"  {fn:<42} | n={len(ds):2d} | Acc={ds['accuracy'].mean():.4f} | "
            f"AUC={ds['roc_auc'].mean():.4f} | NLL={ds['log_loss'].mean():.4f} | ECE={ds['ece'].mean():.4f}"
        )

    df_full = pd.read_csv(results_dir / "deltanet_low_20ep_tabarena_full.csv")
    df_1k = pd.read_csv(results_dir / "deltanet_low_20ep_tabarena_full_n1000.csv")
    m_full = df_full.groupby("dataset")[["accuracy", "roc_auc", "log_loss", "ece", "dataset_num_rows"]].mean()
    m_1k = df_1k.groupby("dataset")[["accuracy", "roc_auc", "log_loss", "ece"]].mean()
    comp = m_full.join(m_1k, lsuffix="_full", rsuffix="_n1k")
    comp["d_auc"] = comp["roc_auc_full"] - comp["roc_auc_n1k"]
    comp["d_nll"] = comp["log_loss_full"] - comp["log_loss_n1k"]
    comp["d_acc"] = comp["accuracy_full"] - comp["accuracy_n1k"]

    bins = [0, 2000, 10000, 50000, 200000]
    labels = ["<=2k", "2k-10k", "10k-50k", ">50k"]
    comp["size_bin"] = pd.cut(comp["dataset_num_rows"], bins=bins, labels=labels)

    print("\n  TabArena Size-Stratified Breakdown (Unattenuated Baseline: full vs 1k cap):")
    strat = {}
    for lbl in labels:
        sub = comp[comp["size_bin"] == lbl]
        strat[lbl] = {
            "n": int(len(sub)),
            "auc_1k": float(sub["roc_auc_n1k"].mean()),
            "auc_full": float(sub["roc_auc_full"].mean()),
            "d_auc": float(sub["d_auc"].mean()),
            "nll_1k": float(sub["log_loss_n1k"].mean()),
            "nll_full": float(sub["log_loss_full"].mean()),
            "d_nll": float(sub["d_nll"].mean()),
            "acc_1k": float(sub["accuracy_n1k"].mean()),
            "acc_full": float(sub["accuracy_full"].mean()),
            "d_acc": float(sub["d_acc"].mean()),
        }
        print(
            f"    {lbl:>8} (n={len(sub):2d}) | AUC: {sub['roc_auc_n1k'].mean():.4f} -> {sub['roc_auc_full'].mean():.4f} "
            f"({sub['d_auc'].mean():+.4f}) | NLL: {sub['log_loss_n1k'].mean():.4f} -> {sub['log_loss_full'].mean():.4f} "
            f"({sub['d_nll'].mean():+.4f})"
        )
    summary["tabarena_stratified"] = strat
    return summary


def analyze_parametric_beta(results_dir: Path) -> dict:
    data = json.loads((results_dir / "parametric_beta_summary.json").read_text())
    layers = np.arange(12)
    out = {}
    print("\n=== SECTION 3: PARAMETRIC BETA DEPTH GRADIENTS ===")
    for key in ["parametric_tstart0_tau256_max4000", "parametric_tstart1000_tau256_max4000"]:
        tau = np.array(data[key]["tau"], dtype=float)
        alp = np.array(data[key]["alpha"], dtype=float)
        r_tau = float(np.corrcoef(layers, tau.mean(axis=1))[0, 1])
        r_alp = float(np.corrcoef(layers, alp.mean(axis=1))[0, 1])
        out[key] = {
            "tau_mean": float(tau.mean()),
            "tau_early_L0_L5": float(tau[:6].mean()),
            "tau_deep_L6_L11": float(tau[6:].mean()),
            "corr_layer_tau": r_tau,
            "alpha_mean": float(alp.mean()),
            "alpha_early_L0_L5": float(alp[:6].mean()),
            "alpha_deep_L6_L11": float(alp[6:].mean()),
            "corr_layer_alpha": r_alp,
        }
        print(
            f"  {key}: tau mean={tau.mean():.1f} (r={r_tau:+.3f}), "
            f"alpha mean={alp.mean():.3f} (r={r_alp:+.3f})"
        )
    return out


def analyze_500rep(results_dir: Path) -> dict:
    r500 = json.loads((results_dir / "results_500rep_t0_256.json").read_text())
    mt = r500["metric_table"]
    tt = r500["timing_table"]
    mem = r500["memory_table"]
    seqlens = sorted(int(k) for k in mt["deltanet_20ep_base"]["roc_auc"])

    print("\n=== SECTION 4: 500-REP LONG-CONTEXT SCALING (Baseline vs OnlineInv t0=256) ===")
    rows = []
    for s in seqlens:
        sk = str(s)
        row = {"N": s}
        for mk, tag in [("deltanet_20ep_base", "base"), ("deltanet_20ep_online_inv", "inv")]:
            for met in ["roc_auc", "ce", "acc"]:
                arr = np.array(mt[mk][met][sk], dtype=float)
                row[f"{tag}_{met}_mean"] = float(np.nanmean(arr))
                row[f"{tag}_{met}_se"] = se(arr)
        for met, higher_better in [("roc_auc", True), ("ce", False), ("acc", True)]:
            d = np.array(mt["deltanet_20ep_online_inv"][met][sk], dtype=float) - np.array(
                mt["deltanet_20ep_base"][met][sk], dtype=float
            )
            row[f"diff_{met}_mean"] = float(np.nanmean(d))
            row[f"diff_{met}_se"] = se(d)
            row[f"inv_wins_{met}"] = int(np.sum(d > 0) if higher_better else np.sum(d < 0))
        row["inv_fit_ms_median"] = float(np.median(tt["deltanet_20ep_online_inv"]["fit_time_ms"][sk]))
        row["inv_pred_ms_median"] = float(np.median(tt["deltanet_20ep_online_inv"]["predict_time_ms"][sk]))
        row["inv_peak_alloc_mb"] = float(np.median(mem["deltanet_20ep_online_inv"]["peak_allocated_mb"][sk]))
        rows.append(row)
        print(
            f"  N={s:>6d} | AUC: {row['base_roc_auc_mean']:.4f} vs {row['inv_roc_auc_mean']:.4f} "
            f"({row['diff_roc_auc_mean']:+.4f}±{row['diff_roc_auc_se']:.4f}) | "
            f"CE: {row['base_ce_mean']:.4f} vs {row['inv_ce_mean']:.4f} "
            f"({row['diff_ce_mean']:+.4f}±{row['diff_ce_se']:.4f})"
        )

    plateau = {}
    for met in ["roc_auc", "ce", "acc"]:
        v8 = np.array(mt["deltanet_20ep_online_inv"][met]["8000"], dtype=float)
        v128 = np.array(mt["deltanet_20ep_online_inv"][met]["128000"], dtype=float)
        d = v128 - v8
        plateau[met] = {"8k": float(v8.mean()), "128k": float(v128.mean()), "diff": float(d.mean()), "se": se(d)}
    print(
        f"  OnlineInv plateau (8k -> 128k): dAUC={plateau['roc_auc']['diff']:+.4f}±{plateau['roc_auc']['se']:.4f}, "
        f"dCE={plateau['ce']['diff']:+.4f}±{plateau['ce']['se']:.4f}, "
        f"dAcc={plateau['acc']['diff']:+.4f}±{plateau['acc']['se']:.4f}"
    )
    return {"scaling_rows": rows, "plateau_8k_to_128k": plateau}


def analyze_rls(results_dir: Path) -> dict:
    rls_g = json.loads((results_dir / "check_rls_gamma.json").read_text())
    rls_tb0 = json.loads((results_dir / "check_rls_tb0.json").read_text())

    print("\n=== SECTION 5: RLS GAMMA SWEEP (5 REPS) & SPECTRAL FILTER ===")
    out = {"gamma_sweep": {}, "tb0_check_128k": {}, "spectral_filter_128k": []}
    for name, d in rls_g["metrics"].items():
        out["gamma_sweep"][name] = {}
        for s in ["500", "4000", "128000"]:
            diag = rls_g["diags"].get(name, {}).get(s, {})
            entry = {
                "roc_auc": float(np.mean(d["roc_auc"][s])),
                "ce": float(np.mean(d["ce"][s])),
                "acc": float(np.mean(d["acc"][s])),
                "snorm": diag.get("snorm"),
                "cond": diag.get("cond"),
            }
            out["gamma_sweep"][name][s] = entry
        e128 = out["gamma_sweep"][name]["128000"]
        print(
            f"  {name:<22} N=128k | AUC={e128['roc_auc']:.4f} | CE={e128['ce']:.4f} | "
            f"Acc={e128['acc']:.4f} | snorm={e128['snorm']} | cond={e128['cond']}"
        )

    for name, d in rls_tb0["metrics"].items():
        diag = rls_tb0["diags"].get(name, {}).get("128000", {})
        out["tb0_check_128k"][name] = {
            "roc_auc": float(np.mean(d["roc_auc"]["128000"])),
            "ce": float(np.mean(d["ce"]["128000"])),
            "acc": float(np.mean(d["acc"]["128000"])),
            "snorm": diag.get("snorm"),
            "cond": diag.get("cond"),
        }

    N, c, bbar = 128000.0, 256.0, 0.5
    for lam in [0.5, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]:
        out["spectral_filter_128k"].append(
            {
                "lambda": lam,
                "rm_param_2cblam": 2.0 * c * bbar * lam,
                "online_inv_gain": float(1.0 - (1.0 + N / c) ** (-c * bbar * lam)),
                "ridge_0.01_gain": float(lam / (lam + 0.01)),
                "ridge_0.002_gain": float(lam / (lam + 0.002)),
            }
        )
    return out


def analyze_oracle(results_dir: Path) -> dict:
    orc = json.loads((results_dir / "oracle_128k_5rep.json").read_text())
    pl = orc["per_layer"]
    s_inv = np.array(pl["s_inv_norm_mean"])
    s_orc = np.array(pl["s_orc_norm_mean"])
    m_inv = np.array(pl["mse_inv_mean"])
    m_orc = np.array(pl["mse_orc_mean"])
    tail = np.array(pl["tail_energy_pct_mean"])
    ratios = m_orc / m_inv
    summary = {
        "mean_s_inv_norm": float(s_inv.mean()),
        "mean_s_orc_norm": float(s_orc.mean()),
        "mean_norm_multiplier": float((s_orc / s_inv).mean()),
        "mse_multiplier_min": float(ratios.min()),
        "mse_multiplier_median": float(np.median(ratios)),
        "mse_multiplier_max": float(ratios.max()),
        "tail_energy_pct_min": float(tail.min()),
        "tail_energy_pct_max": float(tail.max()),
        "per_layer_mse_multiplier": [round(float(x), 1) for x in ratios],
    }
    print("\n=== SECTION 6: 12-LAYER ORACLE DECOMPOSITION (N=128k, 5 REPS) ===")
    print(
        f"  Mean ||S||_F: {summary['mean_s_inv_norm']:.2f} -> {summary['mean_s_orc_norm']:.2f} "
        f"({summary['mean_norm_multiplier']:.2f}x)"
    )
    print(
        f"  Local k->v MSE multiplier across 12 layers: "
        f"{summary['mse_multiplier_min']:.1f}x to {summary['mse_multiplier_max']:.1f}x "
        f"(median {summary['mse_multiplier_median']:.1f}x)"
    )
    print(
        f"  Tail-subspace energy share of ||dS||_F^2: "
        f"{summary['tail_energy_pct_min']:.1f}% to {summary['tail_energy_pct_max']:.1f}%"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("outputs/metrics_summary.json"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "section2_real_world": analyze_real_world(args.results_dir),
        "section3_parametric_beta": analyze_parametric_beta(args.results_dir),
        "section4_500rep_scaling": analyze_500rep(args.results_dir),
        "section5_rls_diagnostics": analyze_rls(args.results_dir),
        "section6_oracle_decomposition": analyze_oracle(args.results_dir),
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete numerical summary to: {args.out}")


if __name__ == "__main__":
    main()
