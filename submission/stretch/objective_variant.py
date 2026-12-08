"""Bonus S4: Dr. GRPO objective variant (no std scaling, fixed max_len normalization)."""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO advantages: center per group without dividing by std."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Normalize total masked token loss by `N * max_len` (Dr. GRPO fixed-constant aggregation)."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total_loss = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Each row of per_token and mask must match in length")
        for val, m in zip(row_loss, row_mask):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("Token losses must be finite numbers")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask values must be int 0 or 1")
            if m == 1:
                total_loss += float(val)

    return total_loss / (len(per_token) * max_len)
