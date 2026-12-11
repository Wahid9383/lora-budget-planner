import random

import pytest

from lora_budget.profile_matrix import policy_cases
from lora_budget.profile_report import copy_split, fit_lookup, fit_regions, region_split


def test_policy_matrix_is_distinct_deterministic_and_separates_holdouts():
    state = random.getstate()
    cases = policy_cases(22)
    assert random.getstate() == state
    assert cases == policy_cases(22)
    assert len(cases) == len({case.plan.actions for case in cases}) == 24
    assert sum(case.split == "calibration" for case in cases) == 14
    holdouts = [case for case in cases if case.split == "prediction_holdout"]
    assert len(holdouts) == 10
    assert all(set(case.plan.actions) == {"KEEP", "CHECKPOINT", "OFFLOAD"} for case in holdouts)
    assert all(case.plan.validate(22) for case in cases)


def test_update_split_agrees_for_one_based_copy_and_zero_based_region_ids():
    for index in range(15):
        assert copy_split({"update": index+1}) == region_split({"update": index})
    assert copy_split({"update": 5}) == "warmup"
    assert copy_split({"update": 10}) == copy_split({"update": 15}) == "holdout"
    assert region_split({"update": 5}) == "calibration"


def test_training_transfer_table_is_robust_to_calibration_outliers():
    rows = [{"bytes": 1024, "blocking_seconds": value} for value in (0.001, 0.001, 0.001, 0.1)]
    table = fit_lookup(rows)
    assert table["by_bytes_seconds"]["1024"] == pytest.approx(0.001)
    with pytest.raises(ValueError):
        fit_lookup([])


def test_region_fit_excludes_warmup_and_heldout_costs():
    rows = [{"update": index, "region": "block.0", "execution": "replay", "outcome": "_StopRecomputationError",
             "seconds": 100 if index < 5 or index in (9, 14) else 1} for index in range(15)]
    fit = fit_regions(rows, "replay")["block.0"]
    assert fit["median_seconds"] == 1
    assert fit["calibration_samples"] == 8
    assert fit["heldout_residuals"]["samples"] == 2
    assert fit["heldout_residuals"]["median_absolute_relative_error"] == pytest.approx(0.99)
