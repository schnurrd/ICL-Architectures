#!/usr/bin/env python3
"""
Regenerate all 5 publication figures (PNG + vector PDF) for:
    "Long-Context Failure Modes of DeltaNet for Tabular In-Context Learning"

Usage:
    python analysis/generate_figures.py --results-dir results --out-dir figures
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BASE = "#C0392B"
C_INV  = "#1F5A96"
C_RLS  = "#D68910"
C_ORC  = "#1E8449"
C_PAR0 = "#7D3C98"
C_PAR1 = "#16A085"
C_GRAY = "#5D6D7E"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": ":",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
    })


def save_fig(fig, out_dir: Path, stem: str):
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png")
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_fig1_tabarena(results_dir: Path, out_dir: Path):
    df_full = pd.read_csv(results_dir / "deltanet_low_20ep_tabarena_full.csv")
    df_1k = pd.read_csv(results_dir / "deltanet_low_20ep_tabarena_full_n1000.csv")
    m_full = df_full.groupby("dataset")[["accuracy", "roc_auc", "log_loss", "ece", "dataset_num_rows"]].mean()
    m_1k = df_1k.groupby("dataset")[["accuracy", "roc_auc", "log_loss", "ece"]].mean()
    comp = m_full.join(m_1k, lsuffix="_full", rsuffix="_n1k")
    comp["d_auc"] = comp["roc_auc_full"] - comp["roc_auc_n1k"]
    comp["d_nll"] = comp["log_loss_full"] - comp["log_loss_n1k"]

    bins = [0, 2000, 10000, 50000, 200000]
    labels = ["<=2k\n(n=10)", "2k-10k\n(n=13)", "10k-50k\n(n=10)", ">50k\n(n=5)"]
    comp["size_bin"] = pd.cut(comp["dataset_num_rows"], bins=bins, labels=labels)
    bin_d_auc = [comp[comp["size_bin"] == l]["d_auc"].mean() for l in labels]
    bin_d_nll = [comp[comp["size_bin"] == l]["d_nll"].mean() for l in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.08, 1.22]})
    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax1.bar(x - w/2 - 0.02, bin_d_auc, w, label=r"$\Delta$ ROC-AUC (higher better)", color=C_INV, alpha=0.9)
    bars2 = ax1.bar(x + w/2 + 0.02, bin_d_nll, w, label=r"$\Delta$ NLL (lower better)", color=C_BASE, alpha=0.88)
    ax1.axhline(0, color="#2C3E50", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Change: Full Length minus 1k Cap")
    ax1.set_title("(a) Unattenuated Baseline across TabArena Size Bins")
    ax1.set_ylim(-0.095, 0.125)
    for b, dx, col in [(bars1, -0.03, C_INV), (bars2, 0.03, C_BASE)]:
        for bar in b:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.004 if h >= 0 else -0.004
            ax1.text(bar.get_x() + bar.get_width()/2 + dx, h + dy, f"{h:+.3f}",
                     ha="center", va=va, fontsize=7.2, fontweight="bold", color=col)
    ax1.legend(loc="upper left", frameon=False)

    big5 = comp[comp["dataset_num_rows"] > 50000].sort_values("dataset_num_rows", ascending=True)
    short_names = {
        "GiveMeSomeCredit": "GiveMeSomeCredit (150k)",
        "customer_satisfaction_in_airline": "Airline Satisfaction (130k)",
        "SDSS17": "SDSS17 (78k)",
        "APSFailure": "APSFailure (76k)",
        "Diabetes130US": "Diabetes130US (72k)",
    }
    for idx, (ds, row) in enumerate(big5.iterrows()):
        ax2.plot([row["roc_auc_full"], row["roc_auc_n1k"]], [idx, idx], color=C_GRAY, lw=2.0, zorder=2)
        ax2.scatter(row["roc_auc_n1k"], idx, color=C_INV, s=55, zorder=3, label="1k Cap (in-dist.)" if idx == 0 else None)
        ax2.scatter(row["roc_auc_full"], idx, color=C_BASE, s=55, marker="D", zorder=3, label="Full Length (unattenuated)" if idx == 0 else None)
        ax2.text(min(row["roc_auc_full"], row["roc_auc_n1k"]) - 0.015, idx, f"{row['d_auc']:+.3f}",
                 ha="right", va="center", fontsize=7.8, fontweight="bold", color=C_BASE if row["d_auc"] < -0.01 else C_GRAY)
    ax2.set_yticks(np.arange(len(big5)))
    ax2.set_yticklabels([short_names[d] for d in big5.index])
    ax2.set_xlabel("ROC-AUC")
    ax2.set_xlim(0.44, 1.03)
    ax2.set_title("(b) ROC-AUC Drop on the 5 Largest TabArena Datasets (>50k)")
    ax2.legend(loc="lower right", frameon=False)
    save_fig(fig, out_dir, "fig1_tabarena_stratified")


def plot_fig2_parametric_beta(results_dir: Path, out_dir: Path):
    data = json.loads((results_dir / "parametric_beta_summary.json").read_text())
    tau_ts0 = np.array(data["parametric_tstart0_tau256_max4000"]["tau"])
    alp_ts0 = np.array(data["parametric_tstart0_tau256_max4000"]["alpha"])
    tau_ts1k = np.array(data["parametric_tstart1000_tau256_max4000"]["tau"])
    alp_ts1k = np.array(data["parametric_tstart1000_tau256_max4000"]["alpha"])

    layers = np.arange(12)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 3.6))

    ax1.fill_between(layers, alp_ts0.min(axis=1), alp_ts0.max(axis=1), color=C_PAR0, alpha=0.14)
    ax1.plot(layers, alp_ts0.mean(axis=1), "-o", color=C_PAR0, lw=1.8, ms=4.2, label=r"$t_{\mathrm{start}}=0$ ($r=+0.86$)")
    ax1.fill_between(layers, alp_ts1k.min(axis=1), alp_ts1k.max(axis=1), color=C_PAR1, alpha=0.14)
    ax1.plot(layers, alp_ts1k.mean(axis=1), "-s", color=C_PAR1, lw=1.8, ms=4.2, label=r"$t_{\mathrm{start}}=1000$ ($r=+0.43$)")
    ax1.axhline(1.0, color=C_INV, ls=":", lw=1.3, label=r"OnlineInv ($\alpha=1$)")
    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel(r"Learned Decay Exponent $\alpha$")
    ax1.set_xticks(layers)
    ax1.set_ylim(0.28, 2.05)
    ax1.set_title(r"(a) Depth Gradient of Exponent $\alpha$")
    ax1.legend(loc="upper left", frameon=False)

    ax2.fill_between(layers, tau_ts0.min(axis=1), tau_ts0.max(axis=1), color=C_PAR0, alpha=0.14)
    ax2.plot(layers, tau_ts0.mean(axis=1), "-o", color=C_PAR0, lw=1.8, ms=4.2, label=r"$t_{\mathrm{start}}=0$ ($r=-0.85$)")
    ax2.fill_between(layers, tau_ts1k.min(axis=1), tau_ts1k.max(axis=1), color=C_PAR1, alpha=0.14)
    ax2.plot(layers, tau_ts1k.mean(axis=1), "-s", color=C_PAR1, lw=1.8, ms=4.2, label=r"$t_{\mathrm{start}}=1000$ ($r=-0.31$)")
    ax2.axhline(256.0, color=C_INV, ls=":", lw=1.3, label=r"OnlineInv ($t_0=256$)")
    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel(r"Learned Scale $\tau$")
    ax2.set_xticks(layers)
    ax2.set_ylim(60, 610)
    ax2.set_title(r"(b) Depth Gradient of Scale $\tau$")
    ax2.legend(loc="upper right", frameon=False)

    t_grid = np.logspace(0, 5, 300)
    m_inv = 1.0 / (1.0 + t_grid / 256.0)
    m_p0 = (1.0 + t_grid[None, :] / tau_ts0.reshape(-1, 1)) ** (-alp_ts0.reshape(-1, 1))
    m_p1 = (1.0 + np.maximum(0.0, t_grid[None, :] - 1000.0) / tau_ts1k.reshape(-1, 1)) ** (-alp_ts1k.reshape(-1, 1))

    ax3.fill_between(t_grid, np.percentile(m_p0, 10, axis=0), np.percentile(m_p0, 90, axis=0), color=C_PAR0, alpha=0.15)
    ax3.plot(t_grid, np.median(m_p0, axis=0), color=C_PAR0, lw=1.8, label=r"Parametric ($t_{\mathrm{start}}=0$)")
    ax3.fill_between(t_grid, np.percentile(m_p1, 10, axis=0), np.percentile(m_p1, 90, axis=0), color=C_PAR1, alpha=0.15)
    ax3.plot(t_grid, np.median(m_p1, axis=0), color=C_PAR1, lw=1.8, label=r"Parametric ($t_{\mathrm{start}}=1000$)")
    ax3.plot(t_grid, m_inv, color=C_INV, lw=2.0, ls="--", label=r"OnlineInv ($t_0=256$)")
    ax3.axvline(1000, color=C_GRAY, ls=":", lw=1.0)
    ax3.axvline(4000, color=C_GRAY, ls=":", lw=1.0)
    ax3.text(850, 1.32, "1k", fontsize=7.4, color=C_GRAY, ha="right")
    ax3.text(4600, 1.32, "4k", fontsize=7.4, color=C_GRAY, ha="left")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_ylim(2e-4, 2.2)
    ax3.set_xlabel("Context Position $t$")
    ax3.set_ylabel("Write-Rate Multiplier $m(t)$")
    ax3.set_title("(c) Effective Decay Envelopes (10-90th pct.)")
    ax3.legend(loc="lower left", frameon=False)
    save_fig(fig, out_dir, "fig2_parametric_beta")


def plot_fig3_500rep(results_dir: Path, out_dir: Path):
    r500 = json.loads((results_dir / "results_500rep_t0_256.json").read_text())
    mt = r500["metric_table"]
    seqlens = np.array(sorted(int(k) for k in mt["deltanet_20ep_base"]["roc_auc"]))

    def get_stats(mk, met):
        means, ses = [], []
        for s in seqlens:
            arr = np.array(mt[mk][met][str(s)], dtype=float)
            means.append(np.nanmean(arr))
            ses.append(np.nanstd(arr, ddof=1) / np.sqrt(np.sum(~np.isnan(arr))))
        return np.array(means), np.array(ses)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))
    specs = [
        ("roc_auc", "ROC-AUC (higher better)", "(a) ROC-AUC", (0.56, 0.77)),
        ("ce", "Cross-Entropy (lower better)", "(b) Cross-Entropy", (0.90, 2.12)),
        ("acc", "Accuracy (higher better)", "(c) Classification Accuracy", (0.28, 0.64)),
    ]
    callout_box = dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#D5D8DC", alpha=0.92)

    for ax, (met, ylab, title, ylim) in zip(axes, specs):
        bm, bs = get_stats("deltanet_20ep_base", met)
        im, is_ = get_stats("deltanet_20ep_online_inv", met)
        ax.fill_between(seqlens, bm - bs, bm + bs, color=C_BASE, alpha=0.15)
        ax.plot(seqlens, bm, "-o", color=C_BASE, lw=2.0, ms=4.2, label="Baseline (no decay)")
        ax.fill_between(seqlens, im - is_, im + is_, color=C_INV, alpha=0.15)
        ax.plot(seqlens, im, "-s", color=C_INV, lw=2.0, ms=4.2, label=r"OnlineInv ($t_0=256$)")
        ax.axvline(1000, color=C_GRAY, ls=":", lw=1.0)
        ax.axvline(8000, color=C_INV, ls="--", lw=0.9, alpha=0.6)
        ax.axvspan(8000, 128000, color=C_INV, alpha=0.05)
        ax.set_xscale("log")
        ax.set_xticks([250, 1000, 4000, 16000, 64000, 128000])
        ax.set_xticklabels(["250", "1k", "4k", "16k", "64k", "128k"])
        ax.set_ylim(*ylim)
        ax.set_xlabel("Context Length $N$")
        ax.set_ylabel(ylab)
        ax.set_title(title)

        if met == "roc_auc":
            ax.text(420, 0.585, "Pretrain\nlimit (1k)", fontsize=7.2, color=C_GRAY, ha="center")
            ax.text(32000, 0.753, "Plateau (8k->128k):\n+0.0002 AUC", fontsize=7.4, color=C_INV, fontweight="bold", ha="center")
            ax.annotate("", xy=(128000, bm[-1]), xytext=(128000, im[-1]), arrowprops=dict(arrowstyle="<->", color="#2C3E50", lw=1.1))
            ax.text(90000, 0.678, "+0.139", ha="right", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50", bbox=callout_box)
        elif met == "ce":
            ax.annotate("", xy=(128000, bm[-1]), xytext=(128000, im[-1]), arrowprops=dict(arrowstyle="<->", color="#2C3E50", lw=1.1))
            ax.text(90000, 1.38, "-0.992", ha="right", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50", bbox=callout_box)
            ax.text(26000, 1.075, "8k->128k:\n+0.005 CE", fontsize=7.4, color=C_INV, fontweight="bold", ha="center")
        elif met == "acc":
            ax.annotate("", xy=(128000, bm[-1]), xytext=(128000, im[-1]), arrowprops=dict(arrowstyle="<->", color="#2C3E50", lw=1.1))
            ax.text(90000, 0.48, "+26.6 pp", ha="right", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50", bbox=callout_box)
            ax.legend(loc="lower left", frameon=False)
    save_fig(fig, out_dir, "fig3_long_context_500rep")


def plot_fig4_rls(results_dir: Path, out_dir: Path):
    rls = json.loads((results_dir / "rls_20rep_summary.json").read_text())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 3.7))

    lam_grid = np.logspace(-3.5, -0.3, 300)
    f_inv = 1.0 - (1.0 + 128000.0 / 256.0) ** (-256.0 * 0.5 * lam_grid)
    f_r01 = lam_grid / (lam_grid + 0.01)
    f_r002 = lam_grid / (lam_grid + 0.002)

    ax1.plot(lam_grid, f_inv, color=C_INV, lw=2.1, label=r"OnlineInv ($N=128\mathrm{k}$)")
    ax1.plot(lam_grid, f_r01, color=C_RLS, lw=1.9, ls="--", label=r"Floored Ridge ($\gamma=0.01$)")
    ax1.plot(lam_grid, f_r002, color=C_PAR1, lw=1.6, ls="-.", label=r"Floored Ridge ($\gamma=0.002$)")
    ax1.axvspan(0.002, 0.02, color=C_RLS, alpha=0.12, label="Mid-spectrum shrinkage")
    ax1.axvline(1.0 / (2 * 256 * 0.5), color=C_GRAY, ls=":", lw=1.1)
    ax1.text(0.0033, 0.92, "RM cutoff\n(2cβλ=1)", fontsize=7.1, color=C_GRAY, ha="right", va="top")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Key Covariance Eigenvalue $\lambda_i$")
    ax1.set_ylabel(r"Spectral Gain $f(\lambda_i)$")
    ax1.set_title("(a) Spectral Filter Mismatch")
    ax1.legend(loc="lower right", frameon=False)

    x2 = np.arange(len(rls["seqlen_labels"]))
    w2 = 0.28
    kl_inv = rls["prior_kl_online_inv"]
    kl_rls = rls["prior_kl_rls_g001"]
    dce = rls["delta_ce_rls_minus_inv"]
    dce_se = rls["delta_ce_se"]
    ax2.bar(x2 - w2, kl_inv, w2, color=C_INV, label="Prior KL: OnlineInv")
    ax2.bar(x2, kl_rls, w2, color=C_RLS, label=r"Prior KL: RLS ($\gamma=0.01$)")
    ax2.bar(x2 + w2, dce, w2, yerr=dce_se, capsize=2.5, color=C_BASE, alpha=0.85, label="Total ΔCE (RLS - Inv)")
    for i in range(len(x2)):
        ax2.text(x2[i], kl_rls[i] + 0.0018, f"{kl_rls[i]/kl_inv[i]:.1f}x", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=C_RLS)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"N={n}" for n in rls["seqlen_labels"]])
    ax2.set_ylabel("Nats (lower better)")
    ax2.set_ylim(0, 0.068)
    ax2.set_title("(b) Calibration Drift Explains CE Loss (20 Reps)")
    ax2.legend(loc="upper left", frameon=False)

    ls = rls["layer_state_shift_128k_rep0"]
    l_idx = np.array(ls["layers"])
    ax3.plot(l_idx, ls["norm_ratio_rls_over_inv"], "-o", color=C_RLS, lw=1.9, ms=4.5, label=r"Norm ratio $\|S_{\mathrm{RLS}}\|_F / \|S_{\mathrm{Inv}}\|_F$")
    ax3.plot(l_idx, ls["cosine_sim_rls_inv"], "-s", color=C_BASE, lw=1.9, ms=4.5, label=r"Cosine sim. $\cos(S_{\mathrm{RLS}}, S_{\mathrm{Inv}})$")
    ax3.axhline(1.0, color=C_GRAY, ls=":", lw=1.0)
    ax3.set_xticks(l_idx)
    ax3.set_ylim(0.35, 1.05)
    ax3.set_xlabel("Layer Index")
    ax3.set_ylabel("Ratio / Cosine Similarity")
    ax3.set_title("(c) Compounding State Shift Across Depth (128k)")
    ax3.legend(loc="lower left", frameon=False)
    save_fig(fig, out_dir, "fig4_rls_failure_mechanism")


def plot_fig5_oracle(results_dir: Path, out_dir: Path):
    orc = json.loads((results_dir / "oracle_128k_5rep.json").read_text())
    e2e = orc["end_to_end"]
    pl = orc["per_layer"]
    layers = np.array(pl["layers"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 3.7))

    m_labels = ["ROC-AUC\n(higher better)", "Accuracy\n(higher better)", "Cross-Entropy\n(lower better)"]
    inv_vals = [e2e["online_inv"]["roc_auc"][0], e2e["online_inv"]["acc"][0], e2e["online_inv"]["ce"][0]]
    inv_errs = [e2e["online_inv"]["roc_auc"][1], e2e["online_inv"]["acc"][1], e2e["online_inv"]["ce"][1]]
    orc_vals = [e2e["oracle"]["roc_auc"][0], e2e["oracle"]["acc"][0], e2e["oracle"]["ce"][0]]
    orc_errs = [e2e["oracle"]["roc_auc"][1], e2e["oracle"]["acc"][1], e2e["oracle"]["ce"][1]]
    deltas = ["+0.122", "+11.4 pp", "-0.275"]

    x5 = np.arange(3)
    w5 = 0.34
    ax1.bar(x5 - w5/2, inv_vals, w5, yerr=inv_errs, capsize=2.5, color=C_INV, label=r"OnlineInv ($t_0=256$)")
    ax1.bar(x5 + w5/2, orc_vals, w5, yerr=orc_errs, capsize=2.5, color=C_ORC, label="Warm-Started Oracle")
    for i in range(3):
        top = max(inv_vals[i] + inv_errs[i], orc_vals[i] + orc_errs[i])
        ax1.text(x5[i], top + 0.035, deltas[i], ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_ORC)
    ax1.set_xticks(x5)
    ax1.set_xticklabels(m_labels)
    ax1.set_ylim(0, 1.32)
    ax1.set_ylabel("Metric Value (mean +/- SE)")
    ax1.set_title("(a) Untapped 128k Headroom (5 Reps)")
    ax1.legend(loc="upper left", frameon=False)

    ax2.errorbar(layers, pl["mse_inv_mean"], yerr=pl["mse_inv_se"], fmt="-s", color=C_INV, lw=1.9, ms=4.2, capsize=2.2, label=r"$\mathcal{E}(S_{\mathrm{Inv}})$")
    ax2.errorbar(layers, pl["mse_orc_mean"], yerr=pl["mse_orc_se"], fmt="-o", color=C_BASE, lw=1.9, ms=4.2, capsize=2.2, label=r"$\mathcal{E}(S_{\mathrm{Oracle}})$")
    ax2.fill_between(layers, pl["mse_inv_mean"], pl["mse_orc_mean"], color=C_BASE, alpha=0.09)
    ax2.set_yscale("log")
    ax2.set_xticks(layers)
    ax2.set_ylim(0.03, 90)
    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel(r"Local MSE $\frac{1}{N}\sum \|k_t^\top S - v_t^\top\|^2$")
    ax2.set_title("(b) Local k -> v MSE Explodes (14x-342x)")
    ax2.text(5.5, 1.5, "14x to 342x higher\nlocal MSE in every layer", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=C_BASE,
             bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=C_BASE, alpha=0.9))
    ax2.legend(loc="upper right", frameon=False)

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    l1 = ax3.errorbar(layers, pl["s_inv_norm_mean"], yerr=pl["s_inv_norm_se"], fmt="-s", color=C_INV, lw=1.8, ms=4.2, capsize=2.2, label=r"$\|S_{\mathrm{Inv}}\|_F$")
    l2 = ax3.errorbar(layers, pl["s_orc_norm_mean"], yerr=pl["s_orc_norm_se"], fmt="-o", color=C_ORC, lw=1.8, ms=4.2, capsize=2.2, label=r"$\|S_{\mathrm{Oracle}}\|_F$")
    l3 = ax3_r.plot(layers, pl["tail_energy_pct_mean"], "--^", color=C_PAR0, lw=1.6, ms=4.2, label=r"$\Delta S$ Tail Energy (%)")
    ax3.set_xticks(layers)
    ax3.set_ylim(0, 27)
    ax3_r.set_ylim(50, 100)
    ax3.set_xlabel("Layer Index")
    ax3.set_ylabel(r"State Norm $\|S\|_F$")
    ax3_r.set_ylabel(r"Tail Share of $\|\Delta S\|_F^2$ (%)", color=C_PAR0)
    ax3_r.tick_params(axis="y", labelcolor=C_PAR0)
    ax3_r.grid(False)
    ax3.set_title("(c) Norm Expansion & Tail Displacement")
    lines = [l1, l2, l3[0]]
    ax3.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=False)
    save_fig(fig, out_dir, "fig5_oracle_decomposition")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_fig1_tabarena(args.results_dir, args.out_dir)
    plot_fig2_parametric_beta(args.results_dir, args.out_dir)
    plot_fig3_500rep(args.results_dir, args.out_dir)
    plot_fig4_rls(args.results_dir, args.out_dir)
    plot_fig5_oracle(args.results_dir, args.out_dir)
    print(f"Saved all 5 figures (PNG + PDF) to: {args.out_dir}")


if __name__ == "__main__":
    main()
