"""Tests for Bonus S4 Dr. GRPO objective variant with hand-calculated examples."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variant import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_hand_calculated():
    # Group [1.0, 1.0, 1.0, 0.0]: mean = 0.75, sample std = 0.5
    rewards = [1.0, 1.0, 1.0, 0.0]
    adv_dr, frac_dr = dr_grpo_advantages(rewards, G=4)
    adv_grpo, frac_grpo = group_advantages(rewards, G=4, scale="group", eps=1e-4)

    assert frac_dr == 0.0 and frac_grpo == 0.0
    assert adv_dr == pytest.approx([0.25, 0.25, 0.25, -0.75])
    # Standard GRPO amplifies by 1 / (0.5 + 1e-4) ≈ 1.9996
    assert adv_grpo == pytest.approx([0.25 / 0.5001, 0.25 / 0.5001, 0.25 / 0.5001, -0.75 / 0.5001])


def test_dr_grpo_aggregate_loss_hand_calculated():
    # Batch of N=2 completions: [[-1.0], [1.0, 1.0, 1.0, 5.0]] with mask [[1], [1, 1, 1, 0]], max_len=4
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]

    # GRPO: ((-1/1) + (3/3)) / 2 = 0.0
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    # DAPO: (-1 + 3) / (1 + 3) = 0.5
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    # Dr. GRPO (max_len=4): (-1 + 3) / (2 * 4) = 0.25
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
