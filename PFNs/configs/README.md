# Training configurations

Each configuration file defines either a `config` variable or a
`get_config(config_index: int = 0, ...)` function that returns a `MainConfig` object.
Keyword arguments of `get_config` are set from the training CLI with repeatable
`--config-arg KEY=VALUE` arguments.

- `transformer/transformer_config.py`: the main TabPFN-style transformer config.
- `fla/fla_config.py`: the main FLA config. It supports `model_type` values `gla`, `mamba2`,
  `deltanet`, `gated_deltanet`, and `linear_attn`, plus options for the sequence mode,
  bidirectionality, final-state readout, the DeltaNet write-rate decay, state weaving, state
  passing, cache chunking, categorical features, and mimetic initialisation.
- `linear_attention/linear_attention_config.py`: the local linear-attention implementation,
  including the layer-local ridge state.
- `two_axis/two_axis_config.py`: TabPFN-v2-style two-axis processing.
- `tabicl_prior/tabicl_prior_config.py`: training on the [TabICLv2 prior](#tabiclv2-prior).
- `transformer_experiments/tabpfn_transformer_masking.py`: transformer attention-masking variants
  (see [masking_doc.md](transformer_experiments/masking_doc.md)).

## Main models of the paper

Use the default transformer config for Softmax and `use_final_norm=False` in `linear_attention_config.py` for Linear Non-Causal.
The released Linear Non-Causal model was trained with PyTorch's default weight initialisation, before the current one was added.
For `fla_config.py`, set `model_type` to `linear_attn` (Linear Causal), `gla` (Linear Gated), `mamba2` (Mamba-2), `gated_deltanet` (Delta Gated) or `deltanet` (all other Delta models).

- For both Delta-FS models, add `final_state_readout=True`.
- For every decay variant, add `deltanet_beta_decay=online_inverse` and `deltanet_beta_decay_t0=256`.
- For Delta + Decay (Int-MT), also add `sequence_mode=Int_MT`, `use_short_conv=True` and `deltanet_beta_decay_tokens_per_step=2`.

## TabICLv2 prior

Generate 6.4 million datasets once for all models (about 640 GB and 400 CPU core hours). Rerun the first command to resume generation.

```bash
python PFNs/pfns/run_prior_generation_cli.py --output-dir exp_outputs/tabicl_prior

python PFNs/pfns/run_training_cli.py PFNs/configs/tabicl_prior/tabicl_prior_config.py \
    --config-arg model=delta_fs_decay
```

See [tabicl_prior_config.py](tabicl_prior/tabicl_prior_config.py) for available models. Use `--config-arg data_dir=<folder>` to specify a different data directory.

Training can start during generation. All models read the same datasets in the same order.

## Curriculum learning parameters

Curriculum learning is configured via `get_config(...)` arguments in configs such as
`transformer/transformer_config.py` and `fla/fla_config.py`.

### Sequence-length stages

- `max_seq_len` (default: `1000`): Upper bound for sampled sequence length.
- `seq_len_stages` (default: `None`): Optional staged sequence-length settings by epoch.
  Entries are applied in order. After the last stage, sampling falls back to a fixed sequence length of `max_seq_len`.
  Every stage max sequence length must be `<= max_seq_len`.
  Supported formats:
  - `(end_epoch, stage_max_seq_len)`
  - `(end_epoch, stage_max_seq_len, eval_pos_split_pct_min, eval_pos_split_pct_max)`
  - `(end_epoch, stage_min_seq_len, stage_max_seq_len, seq_len_distribution)`
  - `(end_epoch, stage_min_seq_len, stage_max_seq_len, seq_len_distribution, eval_pos_split_pct_min, eval_pos_split_pct_max)`

  `seq_len_distribution` is one of:
  - `fixed`: use `stage_max_seq_len`.
  - `uniform`: sample integer sequence length uniformly in `[min_seq_len, max_seq_len]`.
  - `log_uniform`: sample sequence length log-uniformly in `[min_seq_len, max_seq_len]`.
  - `shifted_lognormal`: sample sequence length from a shifted log-normal distribution calibrated for long-sequence staged training.

Examples:

- `--config-arg max_seq_len=16000 --config-arg seq_len_stages='[(5, 2048), (20, 8192), (60, 16000)]'`
- `--config-arg max_seq_len=12000 --config-arg seq_len_stages='[(10, 4000, 80, 80), (30, 12000, 30, 90)]'`
  - First stage: fixed eval split at 80%.
  - Second stage: eval split sampled from 30%-90%.
- `--config-arg max_seq_len=64000 --config-arg seq_len_stages='[(150, 1000, 5000, "uniform"), (200, 5000, 64000, "log_uniform")]'`
  - First stage: sample seq len uniformly from 1k to 5k.
  - Second stage: sample seq len log-uniformly from 5k to 64k.

### Eval-position split (global)

- `eval_pos_split_pct` (default: `None`): Global eval split in percent for `single_eval_pos`.
  - Scalar: fixed split, e.g. `80` means always 80% of sequence length.
  - Pair: range, e.g. `(30, 90)` means sampled uniformly between 30% and 90%.
- Stage-level split values in `seq_len_stages` override the global `eval_pos_split_pct` for those epochs.
- Split percentages must be between 0 and 100, with min `<=` max.
- Leave at least 64 context rows.

### Dynamic batch-size by sequence length

- `batch_size_stages` (default: `None`): Optional sequence-length thresholds for batch size.
  - Format: `[(seq_len_threshold, batch_size), ...]` with increasing thresholds.
  - The first threshold `>= sampled_seq_len` is used.
  - If `sampled_seq_len` exceeds the largest threshold, the last configured batch size is used.
  - Example: `[(4096, 16), (16000, 8), (64000, 4)]`.
- `dynamic_batch_size_compensate_grad_accumulation` (default: `False`):
  - If enabled, each micro-batch contributes optimizer-step progress proportional to
    `dynamic_batch_size / base_batch_size`.
  - This keeps effective batch size approximately stable when dynamic batch sizing is active.
