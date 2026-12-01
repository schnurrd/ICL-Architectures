# Evaluation Workbench

Minimal local harness on top of `PFNs/` to evaluate frozen checkpoints on OpenML/TabArena with optional `O(n)` local-cell inference, long-context DeltaNet write-rate/RLS methods, and Weights & Biases logging.

## Setup

```bash
git clone --recurse-submodules https://github.com/zayac/ICL-Architectures.git
cd ICL-Architectures
uv sync
source .venv/bin/activate
```

## Run Benchmarks

Each run appends per-split rows to `workbench/results/real_world.csv` (gitignored; pass `--overwrite` to replace matching rows):

```bash
# Baseline full-table inference
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method baseline --name deltanet_baseline

# O(n) local_cells inference (4x shifted k-means ~2048 cells blended with full table, alpha=0.7)
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method local_cells --name deltanet_local_cells

# Zero-shot online_inverse write-rate decay (1 / (1 + t / t0))
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method online_inv --t0 256 --name deltanet_online_inv

# Learned per-layer/head parametric beta schedule (from trained best_schedule.pt or uniform params)
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method oracle_beta \
    --beta-schedule-ckpt /path/to/best_schedule.pt --name deltanet_oracle_beta

# Chunked floored-ridge RLS inference (gamma=0.01)
python workbench/run.py --benchmark tabarena_largest_5 \
    --checkpoint /path/to/deltanet/checkpoint.pt --method rls --rls-gamma 0.01 --name deltanet_rls_g001

# Oracle hidden-state optimization on frozen recurrent checkpoints (add --warm-start-online-inv to warm-start from S_inv)
python workbench/run.py --benchmark tabarena_largest_5 \
    --checkpoint /path/to/deltanet/checkpoint.pt --method oracle_state --name deltanet_oracle_state
```

Method flags:
* `local_cells`: `--cell-size`, `--n-grids`, `--alpha`.
* `online_inv`: `--t0` (default `256`).
* `oracle_beta`: `--beta-schedule-ckpt` (or `--beta-t-start`, `--beta-tau`, `--beta-alpha`).
* `rls`: `--rls-lam`, `--rls-gamma`, `--rls-norm-lam`, `--rls-test-beta`, `--rls-weight-mode`, `--rls-chunk-size`.
* `oracle_state`: `--warm-start-online-inv`, `--t0`.

Supported `--benchmark` suites from `PFNs`: `opencc`, `openml_large_dataset`, `tabarena_full`, `tabarena_medium` (>=10k rows), `tabarena_largest_5`. Use `--max-datasets` or `--dataset-ids` for quick checks, or pass multiple `--max-samples` values (e.g. `--max-samples 500 2000 8000 32000 128000`) to sweep table sizes and log scaling curves in W&B.

## Long-Context Scaling & Diagnostic Suite

Synthetic-prior 128k scaling sweeps, parametric-beta training, RLS Prior KL / state-shift diagnostics, 12-layer hidden-state oracle decompositions, and report figure/table scripts live under [`workbench/long_context/`](long_context/README.md).

## Optional: Remote Logging (Weights & Biases)

Remote logging is disabled by default (no W&B account needed). To log run config, summary metrics, and per-split results to [Weights & Biases](https://wandb.ai), pass `--wandb-project` (and optionally `--wandb-entity` or `WANDB_ENTITY`):

```bash
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method local_cells --name deltanet_local_cells \
    --wandb-project icl-eth
```

On compute nodes without internet access, run with `WANDB_MODE=offline` and sync later with `wandb sync`.
