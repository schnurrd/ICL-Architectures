# Adapting Linear-Time Architectures for Tabular In-Context Learning

David Schnurr, Felix Sarnthein, Thomas Hofmann, Imanol Schlag

[![Paper](https://img.shields.io/badge/Paper-2609.36337-B31B1B?logo=arxiv)](https://arxiv.org/abs/2609.36337) [![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE.txt)

Unified framework for comparing sequence-model architectures for in-context learning on tabular classification tasks. Includes modular pretraining pipelines, shared priors, and evaluations of Softmax Attention, (Gated) Linear Attention, (Gated) DeltaNet, and Mamba-2 backbones.

## Installation

Clone the repository with its submodule, the TabPFN-v1 prior:

```bash
git clone --recurse-submodules https://github.com/schnurrd/ICL-Architectures.git
cd ICL-Architectures
```

If the repository was cloned without `--recurse-submodules`, or after pulling changes, run `git submodule update --init --recursive`.

Dependencies are managed with [uv](https://docs.astral.sh/uv/getting-started/installation/). Create the environment and activate it:

```bash
uv sync
source .venv/bin/activate
```

Tested on Linux with an NVIDIA RTX 5070 and CUDA 12.8. Run the tests with `pytest`.

## Pretrained models

Download `manifest.json` and the models you need from the [v1.0.0 release](https://github.com/schnurrd/ICL-Architectures/releases/tag/checkpoints-v1.0.0) into `exp_outputs/checkpoints-v1.0.0/`. Only `softmax.pt` also runs on CPU.

```bash
python PFNs/notebooks/run_real_world_experiments.py \
    --checkpoint-dir exp_outputs/checkpoints-v1.0.0 --models deltanet-final-state-decay.pt
```

`run_synthetic_seq_len_experiments.py` takes the same two options. Omit `--models` to run all 11 models. For TabArena, pass `--preset tabarena` to `run_real_world_experiments.py`. With `--checkpoint-dir`, neither script needs W&B access.

## Training

Models are trained with `run_training_cli.py` from a Python config file that defines a `config` variable or a `get_config(...)` function.

Transformer example:

```bash
python PFNs/pfns/run_training_cli.py PFNs/configs/transformer/transformer_config.py \
    --checkpoint-save-load-prefix PFNs/models_diff \
    --checkpoint-save-load-suffix no_seed \
    --device cuda:0 \
    --no-wandb \
    --config-index 0
```

FLA example:

```bash
python PFNs/pfns/run_training_cli.py PFNs/configs/fla/fla_config.py \
    --device cuda:0 \
    --checkpoint-save-load-prefix PFNs/models_diff \
    --checkpoint-save-load-suffix gla_seed0 \
    --config-arg model_type=gla \
    --config-arg sequence_mode=Comb_ST \
    --config-arg training_setup=high \
    --no-wandb \
    --config-index 0
```

The first training steps of an FLA model can take a few minutes while Triton compiles and autotunes its kernels; later runs reuse the cache.

All models from the paper are trained with the config files in `PFNs/configs/`. Variants such as final-state readout, the write-rate decay, the training setup and the mitigation strategies are selected with repeatable `--config-arg KEY=VALUE` arguments, using the arguments of each config's `get_config`. The configs, the arguments of the 11 main models and the curriculum-learning options are described in [PFNs/configs/README.md](PFNs/configs/README.md). Run the script with `--help` for all options, such as resuming from a W&B run with `--continue-from-wandb`.

W&B logging is on by default and goes to the default entity of the logged-in wandb user. Set `WANDB_ENTITY` to log to a team, set `WANDB_MODE=offline` to sync later with `wandb sync`, or pass `--no-wandb` to train without a wandb account.

## Evaluation

`run_evaluation_cli.py` evaluates a trained model on OpenML benchmarks, from a local checkpoint directory or a wandb run (`--wandb_run_id`):

```bash
python PFNs/pfns/run_evaluation_cli.py \
    --model_path PFNs/models_diff/transformer_config_0_no_seed_default \
    --benchmark opencc \
    --n_splits 5 \
    --output results.csv \
    --batch_size_inference 16
```

This `--model_path` matches the transformer training example above. If wandb is enabled, replace `default` with the wandb run ID printed by the training command. With `--wandb_run_id`, the checkpoint is cached per run and downloaded again only when the W&B artifact is newer.

Available benchmarks are `opencc` (OpenML-CC18, default), `openml_large_dataset`, `tabarena_full`, `tabarena_medium` and `tabarena_largest_5`. Run the script with `--help` for all options. By default, the script limits each dataset to 1,000 rows. To use all rows in the paper’s TabArena datasets, pass `--benchmark tabarena_full --max_samples 1000000`.

## Reproducing the paper

- [Sequence-length comparison and generalization](PFNs/notebooks/seq_len_comparison_and_generalization.ipynb)
- [Real-world experiments](PFNs/notebooks/real_world_experiments.ipynb)
- [Minimal linear-attention sequence-length generalization](PFNs/notebooks/minimal_linear_attention_seq_len_generalization.ipynb)
- [Sequence-length hidden-state debugging](PFNs/notebooks/seq_len_hidden_state_debug.ipynb)
- [DeltaNet effective write rates](PFNs/notebooks/deltanet_effective_beta_plots.ipynb)

The benchmarks themselves are run with [run_synthetic_seq_len_experiments.py](PFNs/notebooks/run_synthetic_seq_len_experiments.py) and [run_real_world_experiments.py](PFNs/notebooks/run_real_world_experiments.py); [report_oracle_real_data.py](PFNs/notebooks/report_oracle_real_data.py) summarises the hidden-state oracle on the largest TabArena datasets.

Use the [pretrained models](#pretrained-models) for the main comparisons. In the first two notebooks, set `CHECKPOINT_DIR` and `CHECKPOINT_MODELS` in the first code cell. Some figures need additional oracle or ablation runs.

For models you [train yourself](#training), replace `wandb_run_id` in the matching [registry entries](PFNs/pfns/experiments/model_benchmarks/model_registry.py) with `"base_path": "<directory containing checkpoint.pt>"`, pass `--no-wandb` to the scripts and set `"enabled": False` in the notebooks' `WANDB` dictionary.

For paired synthetic comparisons across machines, reuse the same `batches.pt` under `exp_outputs/seq_len/fixed_batches/`.

### Minimal sequence-length degradation reproduction

The [minimal reproduction notebook](PFNs/notebooks/minimal_linear_attention_seq_len_generalization.ipynb) is standalone: it trains small causal and non-causal linear-attention PFN variants on short contexts and evaluates them on longer context lengths. At the default settings (two models, 100k steps each), a full run takes about 2 hours on an RTX 5070.

For non-interactive runs, use the [script version](PFNs/notebooks/minimal_linear_attention_seq_len_generalization.py), which writes to `minimal_linear_attention_seq_len_generalization_runs/` and logs to wandb with `--wandb`.

## Repository structure

| Path | Contents |
| --- | --- |
| `PFNs/pfns/` | The `pfns` package: training loop, training and evaluation CLIs, models, priors and experiment code |
| `PFNs/configs/` | Training configs for all models in the paper |
| `PFNs/notebooks/` | Analysis notebooks and benchmark scripts |
| `PFNs/tests/` | Test suite |
| `prior-repos/tabpfn-v1-prior/` | TabPFN-v1 prior (submodule) |

The model architecture is described in the [paper](https://arxiv.org/abs/2609.36337); the backbones are implemented in `PFNs/pfns/model/backbones.py`.

## Citation

```bibtex
@article{schnurr2026adapting,
  title   = {Adapting Linear-Time Architectures for Tabular In-Context Learning},
  author  = {Schnurr, David and Sarnthein, Felix and Hofmann, Thomas and Schlag, Imanol},
  journal = {arXiv preprint arXiv:2609.36337},
  year    = {2026}
}
```

## Credits

This repo builds on:

- [PFNs](https://github.com/SamuelGabriel/PFNs) (Apache 2.0) for the core training pipeline and priors. Used as the starting repository.
- [TabPFN-v1-prior](https://github.com/automl/tabpfn-v1-prior) (Apache 2.0) for the TabPFN v1 prior implementation.

## Similar relevant repositories

- [TabPFN](https://github.com/PriorLabs/TabPFN) the TabPFN model and prior implementation.
- [TFM-Playground](https://github.com/automl/TFM-Playground) (Apache 2.0) open source playground containing nanoTabPFN with more diverse prior support.
- [nanoTabPFN](https://github.com/automl/nanoTabPFN) small educational version of TabPFN.
- [TabICL](https://github.com/soda-inria/tabicl) For the TabICL model and prior implementation from Inria.
