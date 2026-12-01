# Evaluation Workbench

Minimal local harness on top of `PFNs/` to evaluate frozen checkpoints on OpenML/TabArena with optional `O(n)` local-cell inference and Weights & Biases logging.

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

# Oracle hidden-state optimization on frozen recurrent checkpoints
python workbench/run.py --benchmark tabarena_largest_5 \
    --checkpoint /path/to/deltanet/checkpoint.pt --method oracle_state --name deltanet_oracle_state
```

`local_cells` flags: `--cell-size`, `--n-grids`, `--alpha`.

Supported `--benchmark` suites from `PFNs`: `opencc`, `openml_large_dataset`, `tabarena_full`, `tabarena_medium` (>=10k rows), `tabarena_largest_5`. Use `--max-datasets` or `--dataset-ids` for quick checks, or pass multiple `--max-samples` values (e.g. `--max-samples 500 2000 8000 32000 128000`) to sweep table sizes and log scaling curves in W&B.

## Optional: Remote Logging (Weights & Biases)

Remote logging is disabled by default (no W&B account needed). To log run config, summary metrics, and per-split results to [Weights & Biases](https://wandb.ai), pass `--wandb-project` (and optionally `--wandb-entity` or `WANDB_ENTITY`):

```bash
python workbench/run.py --benchmark tabarena_full \
    --checkpoint /path/to/deltanet/checkpoint.pt --method local_cells --name deltanet_local_cells \
    --wandb-project icl-eth
```

On compute nodes without internet access, run with `WANDB_MODE=offline` and sync later with `wandb sync`.
