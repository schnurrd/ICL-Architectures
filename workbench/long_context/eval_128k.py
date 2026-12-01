#!/usr/bin/env python3
"""Section 4: 500-repetition synthetic scaling sweep (N = 250 -> 128k) for Baseline vs OnlineInv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pfns.experiments.model_benchmarks.evaluation import evaluate_models_over_seqlens
from pfns.experiments.model_benchmarks.models import load_models_for_benchmark
from pfns.utils import get_default_device
from workbench.oracle_beta import configure_online_inverse


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpt-dir", type=str, required=True, help="Directory containing checkpoint.pt.")
    parser.add_argument("--out-json", type=str, required=True, help="Output JSON path.")
    parser.add_argument("--t0", type=int, default=256)
    parser.add_argument("--num-repetitions", type=int, default=500)
    parser.add_argument("--num-test-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seqlens",
        type=int,
        nargs="+",
        default=[250, 500, 750, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000],
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else get_default_device()
    ckpt_path = Path(args.ckpt_dir).expanduser().resolve()
    spec = {
        "base_path": str(ckpt_path.parent),
        "checkpoint_name": f"{ckpt_path.name}/checkpoint.pt",
    }

    base_models, base_configs = load_models_for_benchmark({"deltanet_20ep_base": spec}, device=device)
    inv_models, inv_configs = load_models_for_benchmark({"deltanet_20ep_online_inv": spec}, device=device)

    models = {
        "deltanet_20ep_base": base_models["deltanet_20ep_base"],
        "deltanet_20ep_online_inv": configure_online_inverse(
            inv_models["deltanet_20ep_online_inv"], t0=args.t0
        ),
    }
    configs = {
        "deltanet_20ep_base": base_configs["deltanet_20ep_base"],
        "deltanet_20ep_online_inv": inv_configs["deltanet_20ep_online_inv"],
    }

    results = evaluate_models_over_seqlens(
        models=models,
        configs=configs,
        seqlen_list=args.seqlens,
        num_features=10,
        num_classes=5,
        number_of_test_samples=args.num_test_samples,
        number_of_repetitions=args.num_repetitions,
        autocast_models={
            "deltanet_20ep_base": torch.bfloat16,
            "deltanet_20ep_online_inv": torch.bfloat16,
        },
        device=device,
        data_generation_seed=args.seed,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
