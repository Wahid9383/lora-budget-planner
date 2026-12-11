"""Frozen candidate grids, semantic cache identities and paired statistics."""

import copy
import random
import statistics
from collections import Counter

import numpy as np

from .baseline_search import restricted_candidates
from .io import fingerprint
from .profiled_planner import search

FAMILIES = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "J")
THRESHOLDS = (256*1024, 2**20, 4*2**20)
PROTOCOL_SEED = 20261110


def policy_key(policy):
    # A threshold has no runtime effect when OFFLOAD is absent. Policy IDs are
    # labels and do not change execution, so neither creates extra measurements.
    return fingerprint({"actions": list(policy["actions"]), "partition": policy["partition"],
        "copy_mode": policy["copy_mode"], "minimum_offload_bytes":
            policy["minimum_offload_bytes"] if "OFFLOAD" in policy["actions"] else THRESHOLDS[0]})


def runtime_policy(actions, threshold=THRESHOLDS[0]):
    record = {"schema_version": 1, "policy_id": "pending", "actions": list(actions),
              "partition": "decoder_blocks", "copy_mode": "blocking", "minimum_offload_bytes": threshold}
    record["policy_id"] = "policy_"+policy_key(record)[:12]
    return record


def evenly_spaced_actions(blocks, amount):
    if not 1 <= amount <= blocks:
        raise ValueError("Invalid number of evenly spaced checkpoints")
    chosen = {(i*blocks)//amount for i in range(amount)}
    return tuple("CHECKPOINT" if i in chosen else "KEEP" for i in range(blocks))


def candidate_grid(model, budget):
    n = len(model["regions"])
    checkpoint = restricted_candidates(model, budget, "CHECKPOINT", count=12)
    offload = restricted_candidates(model, budget, "OFFLOAD", count=4)
    joint = search(model, budget, width=32, shortlist=12)
    groups = {name: [] for name in FAMILIES}
    def add(family, actions, threshold=THRESHOLDS[0]):
        policy = runtime_policy(actions, threshold)
        if policy_key(policy) not in {policy_key(value) for value in groups[family]}:
            groups[family].append(policy)
    add("B0", ("KEEP",)*n)
    add("B1", ("CHECKPOINT",)*n)
    for threshold in THRESHOLDS:
        add("B2", ("OFFLOAD",)*n, threshold)
        for pattern in (("CHECKPOINT", "OFFLOAD"), ("OFFLOAD", "CHECKPOINT")):
            add("B4", tuple(pattern[i % 2] for i in range(n)), threshold)
    amounts = sorted({1+(i*(n-1))//11 for i in range(12)})
    for amount in amounts:
        add("B3", evenly_spaced_actions(n, amount))
    for actions in checkpoint["actions"]:
        add("B5", actions)
    for actions in offload["actions"]:
        for threshold in THRESHOLDS:
            add("B6", actions, threshold)
    joint_actions = [tuple(row["actions"]) for row in joint["shortlist"]]
    no_copy = [actions for actions in joint_actions if "OFFLOAD" not in actions]
    with_copy = [actions for actions in joint_actions if "OFFLOAD" in actions]
    # Freeze three best no-copy proposals and three distinct offload structures
    # across the same threshold grid as the offload-only baseline. Additional
    # thresholds are measured tuning proposals, not stale model predictions.
    for actions in no_copy[:3]:
        add("J", actions)
    for actions in with_copy[:3]:
        for threshold in THRESHOLDS:
            add("J", actions, threshold)
    for actions in joint_actions+checkpoint["actions"]:
        if len(groups["J"]) >= 12:
            break
        add("J", actions)
    if any(len(group) > 12 for group in groups.values()):
        raise RuntimeError("Per-family tuning allowance exceeded")
    unique = {policy_key(policy): policy for group in groups.values() for policy in group}
    return {"families": groups, "unique_policies": unique,
        "search": {"B5": {k:v for k,v in checkpoint.items() if k != "actions"},
                   "B6": {k:v for k,v in offload.items() if k != "actions"},
                   "J": {k:v for k,v in joint.items() if k not in ("shortlist", "family_results")}},
        "unsupported": {"B1_segment_2_and_4": "Grouped checkpoint execution has no validated backend; decoder-block segment size one only",
            "O1": "Optional native/compiler path lacks matched capability and cost validation",
            "O2": "Optional external trainer path lacks matched LoRA execution"},
        "threshold_prediction_contract": "Default-threshold measured model proposes actions; 1/4 MiB variants require actual tuning and receive no inherited prediction-feasibility claim"}


def measurement_key(config, policy, mode, warmup, measured, source_hashes, workload_fingerprint):
    return fingerprint({"config": config, "policy": policy_key(policy), "mode": mode,
        "warmup": warmup, "measured": measured, "source": source_hashes, "workload_fingerprint": workload_fingerprint})


def summarize_inventory(actual, metrics, config):
    measured = [row for row in metrics if not row["warmup"]]
    if len(measured) != actual["measured_updates"]:
        raise ValueError("Incomplete measured-update records")
    wall = actual["timed_block_seconds"]
    if wall <= 0:
        raise ValueError("Invalid primary timed block")
    transfers, replay_seconds = {}, 0.
    before, after = actual.get("runtime_after_warmup"), actual.get("runtime_after_timed_block")
    if before and after:
        for direction in ("D2H", "H2D"):
            for unit in ("bytes", "count"):
                name = direction+"_"+unit
                transfers[name] = after["saved_tensors"]["counts"].get(name, 0)-before["saved_tensors"]["counts"].get(name, 0)
        replay_seconds = after["replay_seconds"]-before["replay_seconds"]
    else:
        transfers = {direction+"_"+unit: 0 for direction in ("D2H", "H2D") for unit in ("bytes", "count")}
    return {"seconds_per_update": wall/len(measured), "updates_per_second": len(measured)/wall,
        "microsteps_per_update": config["train"]["accumulation"],
        "measured_forward_tokens": sum(row["forward_tokens"] for row in measured),
        "measured_supervised_tokens": sum(row["target_tokens"] for row in measured),
        "forward_tokens_per_second": sum(row["forward_tokens"] for row in measured)/wall,
        "supervised_tokens_per_second": sum(row["target_tokens"] for row in measured)/wall,
        "measured_transfers": transfers, "measured_replay_seconds": replay_seconds,
        "peak_allocated_bytes": actual["memory"]["max_allocated_bytes"],
        "peak_reserved_bytes": actual["memory"]["max_reserved_bytes"],
        "process_envelope_bytes": actual["memory"]["max_reserved_bytes"]+config["train"]["external_allowance_bytes"],
        "sampled_process_peak_bytes": actual["sampling"]["process_device_sampled_peak_bytes"],
        "host_rss_sum_peak_bytes": actual["sampling"]["parent_rss_peak_bytes"]+actual["sampling"]["worker_rss_sum_peak_bytes"],
        "owned_pinned_peak_bytes": actual["sampling"].get("peak_owned_pinned_pool_bytes", 0)}


def classify_inventory(actual, reference_digest, workload_matches, exited_cleanly=True):
    checks = {"native_checks": actual["status"] == "passed" and all(actual["checks"].values()),
        "adapters_match_KEEP": actual["adapters_after_sha256"] == reference_digest,
        "workload_matches": workload_matches, "clean_exit": exited_cleanly,
        "memory_envelope": actual["envelope"]["passed"]}
    contaminated = bool(actual["sampling"].get("other_compute_pids_on_assigned_gpu"))
    status = "passed" if all(checks.values()) else "incorrect" if not checks["adapters_match_KEEP"] else "rejected"
    if contaminated:
        status = "contaminated"
    elif not checks["memory_envelope"]:
        status = "over_budget"
    return status, checks


def freeze_selection(tuning):
    result = {}
    for budget, cell in tuning.items():
        result[budget] = {}
        for family, keys in cell["family_candidates"].items():
            feasible = [(key, cell["runs"][key]) for key in keys if cell["runs"][key]["status"] == "passed"]
            winner = min(feasible, key=lambda pair: pair[1]["metrics"]["seconds_per_update"]) if feasible else None
            result[budget][family] = {"status": "selected" if winner else "no_measured_feasible_candidate",
                "policy_key": winner[0] if winner else None, "tuning_run": winner[1]["directory"] if winner else None}
    return result


def repetition_order(selection, repetitions=5, seed=PROTOCOL_SEED):
    if repetitions != 5:
        raise ValueError("The primary protocol requires five process repetitions")
    units = sorted({(budget, row["policy_key"]) for budget, cell in selection.items()
                    for row in cell.values() if row["status"] == "selected"})
    rng, result = random.Random(seed), []
    for repetition in range(repetitions):
        block = units.copy()
        rng.shuffle(block)
        result.extend({"repetition": repetition, "budget": budget, "policy_key": key} for budget, key in block)
    return result


def paired_ratio(baseline, joint, samples=10000):
    if len(baseline) != 5 or len(joint) != 5 or any(value <= 0 for value in [*baseline, *joint]):
        raise ValueError("Five positive paired process measurements are required")
    ratios = np.asarray(baseline)/np.asarray(joint)
    rng = np.random.default_rng(PROTOCOL_SEED)
    bootstrap = np.median(ratios[rng.integers(0, 5, size=(samples, 5))], axis=1)
    return {"paired_speed_ratio": float(np.median(ratios)),
        "paired_95_percent_percentile_interval": [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
        "independent_process_pairs": 5, "sampling_unit": "paired_fresh_process_repetition", "bootstrap_samples": samples}
