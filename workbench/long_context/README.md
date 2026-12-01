# Long-Context DeltaNet Diagnostics & Report Reproduction

Scripts and reference artifacts reproducing all numerical tables and Figures 1–5 from *"Long-Context Failure Modes of DeltaNet for Tabular In-Context Learning"*.

## 1. Recompute All Tables & Figures from Saved Artifacts

```bash
python workbench/long_context/compute_all_metrics.py \
    --results-dir workbench/long_context/results \
    --out workbench/long_context/outputs/metrics_summary.json

python workbench/long_context/generate_figures.py \
    --results-dir workbench/long_context/results \
    --out-dir workbench/long_context/figures
```

## 2. Re-Run GPU Experiments End-to-End

Set `CKPT_DIR` to the 20-epoch unattenuated DeltaNet checkpoint directory (`deltanet_beta_decay=none`, `training_setup=low`, `epochs=20`):

```bash
# Section 2: Real-world OpenCC & TabArena benchmarks (via main workbench CLI)
python workbench/run.py --benchmark opencc --checkpoint "$CKPT_DIR" --method baseline --name deltanet_low_20ep_opencc
python workbench/run.py --benchmark tabarena_full --checkpoint "$CKPT_DIR" --method baseline --max-samples 1000 1000000 --name deltanet_low_20ep_tabarena
python workbench/run.py --benchmark tabarena_full --checkpoint "$CKPT_DIR" --method online_inv --t0 256 --name deltanet_low_20ep_online_inv

# Section 3: Train learned per-layer/head parametric beta schedules
python workbench/long_context/train_oracle_beta.py \
    --model_dir "$CKPT_DIR" --mode parametric --t_start 0 --init_tau 256 --train_lens 500 1000 2000 4000 --steps 100
python workbench/long_context/train_oracle_beta.py \
    --model_dir "$CKPT_DIR" --mode parametric --t_start 1000 --init_tau 256 --train_lens 500 1000 2000 4000 --steps 100

# Section 4: 500-rep synthetic scaling sweep (N = 250 -> 128k)
python workbench/long_context/eval_128k.py \
    --ckpt-dir "$CKPT_DIR" \
    --out-json workbench/long_context/results/results_500rep_t0_256.json \
    --t0 256 --num-repetitions 500

# Section 5: Floored-ridge RLS gamma & test_beta sweeps (5 reps) + Prior KL / state shift (20 reps)
python workbench/long_context/eval_rls.py \
    --ckpt-dir "$CKPT_DIR" --suite gamma \
    --out-json workbench/long_context/results/check_rls_gamma.json
python workbench/long_context/eval_rls.py \
    --ckpt-dir "$CKPT_DIR" --suite tb0 \
    --out-json workbench/long_context/results/check_rls_tb0.json
python workbench/long_context/diag_rls_phase2.py \
    --ckpt-dir "$CKPT_DIR" --num-repetitions 20 \
    --out-json workbench/long_context/results/rls_20rep_summary.json

# Section 6: 5-rep warm-started 12-layer hidden-state oracle decomposition at N = 128k
python workbench/long_context/diag_oracle_diff_5rep.py \
    --ckpt-dir "$CKPT_DIR" --seqlen 128000 --num-repetitions 5 \
    --out-json workbench/long_context/results/oracle_128k_5rep.json
```
