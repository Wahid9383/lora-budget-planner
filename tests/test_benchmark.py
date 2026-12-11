import copy

import pytest

from lora_budget.benchmark import aggregate
from lora_budget.benchmark_protocol import (classify_inventory, freeze_selection, measurement_key,
    paired_ratio, policy_key, repetition_order, runtime_policy, summarize_inventory)
from lora_budget.endurance import assess_growth


def test_semantic_dedup_keeps_caps_hardware_and_regimes_distinct():
    keep = runtime_policy(("KEEP", "CHECKPOINT"))
    alias = {**keep, "policy_id": "different_label", "minimum_offload_bytes": 4*2**20}
    assert policy_key(keep) == policy_key(alias)
    offload = runtime_policy(("KEEP", "OFFLOAD"))
    assert policy_key(offload) != policy_key({**offload, "minimum_offload_bytes": 4*2**20})
    def key(cap=100, measured=10, hardware="one"):
        return measurement_key({"train": {"budget_total_bytes": cap}}, keep, "benchmark", 5, measured, {"train": "sha"}, hardware)
    assert len({key(), key(cap=200), key(measured=50), key(hardware="two")}) == 4


def test_measured_token_and_copy_denominators_exclude_warmup():
    def runtime(count, seconds):
        return {"saved_tensors": {"counts": {"D2H_bytes": count, "H2D_bytes": count}}, "replay_seconds": seconds}
    actual = {"measured_updates": 2, "timed_block_seconds": 10, "runtime_after_warmup": runtime(100, 2),
        "runtime_after_timed_block": runtime(140, 5), "memory": {"max_allocated_bytes": 4, "max_reserved_bytes": 5},
        "sampling": {"process_device_sampled_peak_bytes": 6, "parent_rss_peak_bytes": 7, "worker_rss_sum_peak_bytes": 0}}
    metrics = [{"warmup": True, "forward_tokens": 1000, "target_tokens": 800},
               {"warmup": False, "forward_tokens": 10, "target_tokens": 5},
               {"warmup": False, "forward_tokens": 20, "target_tokens": 9}]
    result = summarize_inventory(actual, metrics, {"train": {"accumulation": 4, "external_allowance_bytes": 2}})
    assert result["forward_tokens_per_second"] == 3 and result["supervised_tokens_per_second"] == 1.4
    assert result["seconds_per_update"] == 5 and result["measured_transfers"]["D2H_bytes"] == 40
    assert result["measured_replay_seconds"] == 3


def test_selection_excludes_faster_incorrect_oom_and_contaminated_trials():
    runs = {name: {"status": status, "metrics": {"seconds_per_update": seconds}, "directory": name}
            for name, status, seconds in (("valid", "passed", 2), ("fast", "incorrect", .5),
                                          ("oom", "oom", 0), ("busy", "contaminated", .1))}
    result = freeze_selection({"tight": {"family_candidates": {"J": list(runs)}, "runs": runs}})
    assert result["tight"]["J"]["policy_key"] == "valid"


def test_order_pairs_five_fresh_processes_and_deduplicates_family_aliases():
    selection = {name: {"J": {"status": "selected", "policy_key": "same"},
                        "B5": {"status": "selected", "policy_key": "same"},
                        "B0": {"status": "no_measured_feasible_candidate", "policy_key": None}}
                 for name in ("tight", "middle", "loose")}
    order = repetition_order(selection)
    assert order == repetition_order(selection) and len(order) == 15
    assert all(sum(row["budget"] == name and row["repetition"] == repetition for row in order) == 1
               for name in selection for repetition in range(5))


def test_bootstrap_uses_five_process_pairs_and_preserves_identical_policy_result():
    ratios = paired_ratio([2, 4, 6, 8, 10], [1, 2, 3, 4, 5], samples=1000)
    assert ratios["paired_speed_ratio"] == 2 and ratios["paired_95_percent_percentile_interval"] == [2, 2]
    assert paired_ratio([1]*5, [1]*5)["paired_speed_ratio"] == 1
    with pytest.raises(ValueError, match="Five"):
        paired_ratio([1]*4, [1]*4)


def test_endurance_detects_leaks_and_requires_all_post_warmup_updates():
    points = [{"update": index, "allocated_bytes": 100, "reserved_bytes": 200, "pinned_owned_bytes": 50,
        "live_handles": 0, "active_pinned_bytes": 0, "pending_events": 0, "pinned_limit_bytes": 100} for index in range(210)]
    assert assess_growth(points)["allocated_growth_bytes"] == 0
    points[120].update(allocated_bytes=100+17*2**20, live_handles=1, pinned_owned_bytes=51)
    result = assess_growth(points)
    assert result["allocated_growth_bytes"] > 16*2**20 and not result["handles_and_events_drained"]
    assert result["pinned_owned_growth_bytes"] == 1
    with pytest.raises(ValueError, match="200"):
        assess_growth(points[:-1])


def final_fixture():
    selection = {budget: {"J": {"policy_key": "same"}, "B5": {"policy_key": "same"}, "B0": {"policy_key": None}}
                 for budget in ("tight", "middle", "loose")}
    rows = [{"budget": budget, "policy_key": "same", "status": "passed", "repetition": rep,
        "directory": f"{budget}/{rep}", "metrics": {"seconds_per_update": 1+rep*.1, "process_envelope_bytes": 100,
        "sampled_process_peak_bytes": 90, "forward_tokens_per_second": 10, "supervised_tokens_per_second": 5}}
        for budget in selection for rep in range(5)]
    protocol = {"budgets": {budget: {"budget_total_bytes": 200} for budget in selection}, "profile_fingerprint": "sha"}
    return protocol, selection, rows


def test_final_gate_refuses_missing_or_reused_processes():
    protocol, selection, rows = final_fixture()
    result = aggregate(protocol, selection, rows, {"same": {"status": "passed"}})
    assert result["benchmark_gate"] == "passed" and result["comparisons"]["tight"]["identical_policy"]
    assert result["comparisons"]["tight"]["paired_speed_ratio"] == 1
    duplicate = copy.deepcopy(rows)
    duplicate[1]["directory"] = duplicate[0]["directory"]
    assert aggregate(protocol, selection, duplicate, {"same": {"status": "passed"}})["benchmark_gate"] == "failed"
    assert aggregate(protocol, selection, rows[:-1], {"same": {"status": "passed"}})["benchmark_gate"] == "failed"
