"""Frozen training groups and strict paired trajectory comparisons."""

import math

from .io import fingerprint


def epoch_groups(block_count, microbatch, accumulation):
    """Use each packed block exactly once, including the final partial update."""
    if min(block_count, microbatch, accumulation) <= 0:
        raise ValueError("Block and layout counts must be positive")
    width = microbatch * accumulation
    return [list(range(start, min(start + width, block_count)))
            for start in range(0, block_count, width)]


def token_target(inputs, labels, groups):
    import numpy as np

    order = [index for group in groups for index in group]
    if len(set(order)) != len(order) or sorted(order) != list(range(len(inputs))):
        raise ValueError("One epoch must cover every packed block exactly once")
    return {"updates": len(groups), "blocks": len(order),
            "forward_tokens": int(inputs.size),
            "supervised_target_tokens": int(np.count_nonzero(labels[:, 1:] != -100)),
            "grouping_sha256": fingerprint(groups), "last_group_blocks": len(groups[-1])}


def compare_trajectories(reference, candidate):
    """Numerical equality gate; timings and memory are deliberately excluded."""
    def identity(rows):
        return [{key: row[key] for key in (
            "update", "block_ids", "loss", "gradient_norm_before_clipping",
            "target_tokens", "forward_tokens", "optimizer_step_skipped",
            "scaler_before", "scaler_after", "gradient_sha256", "adapter_sha256")}
                for row in rows]
    a, b = identity(reference), identity(candidate)
    checks = {"same_update_count": len(a) == len(b) and len(a) > 0,
              "identical_groups_tokens_losses_gradients_and_adapters": a == b,
              "finite_losses": all(math.isfinite(row["loss"]) for row in a + b),
              "no_skipped_updates": all(not row["optimizer_step_skipped"] for row in a + b)}
    paired = list(zip(a, b))
    return {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
            "compared_updates": len(paired),
            "max_absolute_loss_difference": max((abs(x["loss"]-y["loss"]) for x, y in paired), default=None),
            "first_different_update": next((x["update"] for x, y in paired if x != y), None)}


def compare_training_states(reference, candidate):
    fields = ("training_seed", "completed_updates", "next_block", "forward_tokens",
              "supervised_target_tokens", "skipped_updates", "grouping_sha256")
    return {field: reference[field] == candidate[field] for field in fields}
