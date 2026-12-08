# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sol_execbench.sol_score."""

import math

import pytest

from sol_execbench.sol_score import sol_score


def test_sol_score_anchor_points():
    assert sol_score(1.5, 1.5, 1.0) == pytest.approx(0.5)
    assert sol_score(1.0, 1.5, 1.0) == pytest.approx(1.0)
    assert sol_score(2.0, 1.5, 1.0) == pytest.approx(1.0 / 3.0)


def test_sol_score_clamped_without_singularity_below_sol():
    """Sub-SOL latencies must stay within [0, 1] and never raise ZeroDivisionError or go negative."""
    for t_k in (0.99, 0.6, 0.5, 0.4, 1e-6):
        score = sol_score(t_k, 1.5, 1.0)
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0
        assert score == 1.0


def test_sol_score_nonpositive_and_nonfinite_inputs():
    assert sol_score(0.0, 1.5, 1.0) == 0.0
    assert sol_score(-0.1, 1.5, 1.0) == 0.0
    assert sol_score(1.0, 1.5, 0.0) == 0.0
    assert sol_score(1.0, 0.0, 1.0) == 0.0
    assert sol_score(1.0, -1.0, 1.0) == 0.0
    assert sol_score(1.0, 1.0, 1.0) == 1.0
    assert sol_score(1.2, 1.0, 1.0) == 0.0
    assert sol_score(float("nan"), 1.5, 1.0) == 0.0
    assert sol_score(1.0, float("nan"), 1.0) == 0.0
    assert sol_score(1.0, 1.5, float("nan")) == 0.0
    assert sol_score(float("inf"), 1.5, 1.0) == 0.0
    assert sol_score(float("-inf"), 1.5, 1.0) == 0.0
