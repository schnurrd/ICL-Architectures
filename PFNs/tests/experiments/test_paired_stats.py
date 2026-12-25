"""Tests for the paired statistics shared by the benchmark analyses."""

from __future__ import annotations

import numpy as np
import pytest

from pfns.experiments.model_benchmarks.paired_stats import (
    equivalence_test,
    holm_correct,
    paired_test,
)


# --------------------------------------------------------------------------
# Holm correction
# --------------------------------------------------------------------------


def test_holm_restores_input_order_and_enforces_monotonicity() -> None:
    adjusted, rejected = holm_correct([0.5, 0.02, 0.001, 0.021])
    # In sorted order, the running maximum lifts 2 * 0.021 to 3 * 0.02.
    assert adjusted == pytest.approx([0.5, 0.06, 0.004, 0.06])
    assert rejected == [False, False, True, False]


# --------------------------------------------------------------------------
# Effect size
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Paired test
# --------------------------------------------------------------------------


def test_paired_test_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(0)
    control = rng.normal(0.74, 0.01, 200)
    # A varying shift, as in real data: a perfectly constant one gives the
    # bootstrap zero variance and a degenerate zero-width interval.
    arm = control + rng.normal(0.02, 0.004, 200)

    result = paired_test(arm, control)

    assert result.n_pairs == 200
    assert result.mean_delta == pytest.approx(0.02, abs=0.002)
    assert result.p_value < 1e-10
    assert result.rank_biserial > 0.95
    assert result.ci_low < result.mean_delta < result.ci_high


# --------------------------------------------------------------------------
# Equivalence (TOST)
# --------------------------------------------------------------------------


def test_tost_margin_controls_the_conclusion() -> None:
    rng = np.random.default_rng(0)
    control = rng.normal(0.74, 0.005, 300)
    arm = control + 0.004

    assert not equivalence_test(arm, control, margin=0.002)["equivalent"]
    assert equivalence_test(arm, control, margin=0.01)["equivalent"]
