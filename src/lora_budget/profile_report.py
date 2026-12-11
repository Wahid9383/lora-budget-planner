"""Fit only declared calibration costs and audit the profile gate."""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import ROOT
from .costs import fit_transfer, residuals
from .io import read_json, utc_now, write_json
from .policies import resolve_plan
from .workload_protocol import workload_scope


@dataclass(frozen=True)
class CostTable:
    schema_version: int
    workload_key_sha256: str
    transfers: dict
    original_region_costs: dict
    replay_region_costs: dict
    calibration_policies: list
    prediction_holdout_policies: list
    action_eligibility: dict


def copy_split(event, warmup=5):
    index = event["update"] - warmup - 1  # Hook manager update IDs start at one.
    return "warmup" if index < 0 else "holdout" if index % 5 == 4 else "calibration"


def region_split(row, warmup=5):
    index = row["update"] - warmup  # Region update IDs start at zero.
    return "warmup" if index < 0 else "holdout" if index % 5 == 4 else "calibration"


def fit_lookup(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["bytes"] <= 0 or not math.isfinite(row["blocking_seconds"]) or row["blocking_seconds"] <= 0:
            raise ValueError("Copy payloads and durations must be positive and finite")
        grouped[str(row["bytes"])].append(row["blocking_seconds"])
    if not grouped:
        raise ValueError("Empty transfer calibration")
    return {"kind": "calibration_only_per_size_median", "by_bytes_seconds": {
        size: statistics.median(values) for size, values in grouped.items()}}


def error_summary(rows, predictor, value="blocking_seconds"):
    errors = []
    for row in rows:
        measured = row[value]
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError("Cost residuals require positive finite measured durations")
        errors.append(abs(predictor(row) - measured) / measured)
    if not errors:
        raise ValueError("Cost residuals require nonempty held-out samples")
    return {"samples": len(errors), "median_absolute_relative_error": statistics.median(errors),
            "p95_absolute_relative_error": float(np.quantile(errors, 0.95)),
            "maximum_absolute_relative_error": max(errors)}


def fit_regions(rows, execution):
    groups = defaultdict(list)
    for row in rows:
        if row["execution"] == execution:
            groups[row["region"]].append(row)
    result = {}
    for name, group in groups.items():
        calibration = [row for row in group if region_split(row) == "calibration"]
        held = [row for row in group if region_split(row) == "holdout"]
        values = [row["seconds"] for row in calibration]
        median = statistics.median(values)
        result[name] = {"median_seconds": median, "mean_seconds": statistics.mean(values),
            "calibration_samples": len(values), "coefficient_of_variation": statistics.pstdev(values) / statistics.mean(values),
            "heldout_residuals": error_summary(held, lambda row: median, value="seconds"),
            "observed_outcomes": dict(Counter(row["outcome"] for row in group)),
            "clock": "cuda_event_stream_range", "inclusive": True}
    return result


def aten_histogram(path):
    events = read_json(path)["traceEvents"]
    return Counter(event["name"] for event in events
                   if event.get("cat") == "cpu_op" and event.get("name", "").startswith("aten::"))


def audit_copy_lifetime_join(directory):
    runtime_ids = set()
    with (directory / "tensor_events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "pack" and event.get("runtime_handle") is not None:
                runtime_ids.add(event["runtime_handle"])
    events = read_json(directory / "activation_transfer_events.json")
    observed = [event for event in events if event["update"] == 1 or event["update"] > 5]
    return {"observed_copy_events": len(observed), "saved_runtime_handles": len(runtime_ids),
            "all_observed_copies_join_saved_handles": bool(observed) and all(event["handle"] in runtime_ids for event in observed),
            "host_intervals_and_payload_addresses_present": bool(observed) and all(
                event["complete_monotonic_ns"] >= event["issue_monotonic_ns"] and event["payload_storage_address"] > 0
                for event in observed)}


def generate(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    cfg = manifest["config"]
    resolve_plan(cfg, "mixed")
    cases, runs = manifest["cases"], root / "runs"
    calibration = [case for case in cases if case["split"] == "calibration"]
    holdouts = [case for case in cases if case["split"] == "prediction_holdout"]
    summaries, keys = {}, set()
    for process in read_json(root / "process_runs.json"):
        directory = Path(process["path"])
        summaries[process["name"]] = read_json(directory / "inventory.json")
        keys.add(read_json(directory / "workload_key.json")["sha256"])
    transfer_root = root / "transfers"
    transfer_pilot = read_json(transfer_root / "cost_table.json")
    keys.add(transfer_pilot["workload_key_sha256"])
    workload = read_json(transfer_root / "workload_key.json")
    events = read_json(transfer_root / "training_offload/activation_transfer_events.json")
    transfers = {}
    for direction in ("D2H", "H2D"):
        train = [row for row in events if row["direction"] == direction and copy_split(row) == "calibration"]
        held = [row for row in events if row["direction"] == direction and copy_split(row) == "holdout"]
        lookup = fit_lookup(train)
        line = fit_transfer(train)
        transfers[direction] = {"primary_model": lookup, "interpretable_linear_model": line,
            "calibration_samples": len(train), "heldout_samples": len(held),
            "heldout_lookup_residuals": error_summary(held, lambda row: lookup["by_bytes_seconds"][str(row["bytes"])]),
            "heldout_linear_residuals": residuals(line, held),
            "timing_contract": "Runtime blocking host duration; H2D includes GPU allocation and both include instrumentation overhead."}
    original = fit_regions(read_json(runs / "keep_regions/region_times.json"), "original")
    replay = fit_regions(read_json(runs / "checkpoint_regions/region_times.json"), "replay")
    timing_summaries = {name: read_json(runs / f"{name}_regions/region_timing_summary.json")
                        for name in ("keep", "checkpoint", "offload", "mixed")}
    graph_probes = {}
    for family in ("keep", "checkpoint"):
        left = aten_histogram(runs / f"{family}_graph_a/diagnostic_trace.json")
        right = aten_histogram(runs / f"{family}_graph_b/diagnostic_trace.json")
        graph_probes[family] = {"same_aten_histogram": bool(left) and left == right,
            "operator_counts_a": dict(left), "operator_counts_b": dict(right),
            "contract": "Observed eager ATen multiset and shape signatures; not proof of arbitrary graph equivalence."}
    write_json(root / "token_value_graph_checks.json", graph_probes)
    action_eligibility = {}
    for family in ("checkpoint", "offload", "mixed"):
        state = summaries[f"{family}_benchmark"]["diagnostics"]["runtime_policy"]["saved_tensors"]
        action_eligibility[family] = {"minimum_offload_bytes": state["minimum_offload_bytes"],
                                     "selected": state["selected"], "keep_reasons": state["keep_reasons"]}
    copy_joins = {family: audit_copy_lifetime_join(runs / f"{family}_diagnostic") for family in ("offload", "mixed")}
    write_json(root / "copy_lifetime_join_audit.json", copy_joins)
    table = CostTable(1, workload["sha256"], transfers, original, replay,
                     [case["name"] for case in calibration], [case["name"] for case in holdouts], action_eligibility)
    write_json(root / "cost_table.json", asdict(table))
    rows, same_adapters = [], set()
    for case in calibration:
        name = case["name"]
        bench, diagnostic = summaries[f"{name}_benchmark"], summaries[f"{name}_diagnostic"]
        same_adapters.update((bench["adapters_after_sha256"], diagnostic["adapters_after_sha256"]))
        rows.append({"policy": name, "benchmark_seconds_per_update": bench["seconds_per_update"],
            "diagnostic_seconds_per_update": diagnostic["seconds_per_update"],
            "diagnostic_overhead_ratio": diagnostic["seconds_per_update"] / bench["seconds_per_update"],
            "peak_allocated_bytes": bench["memory"]["max_allocated_bytes"],
            "peak_reserved_bytes": bench["memory"]["max_reserved_bytes"],
            "owned_pinned_peak_bytes": bench["sampling"].get("peak_owned_pinned_pool_bytes", 0)})
    instrumentation = {name: {
        "regions_over_benchmark": summaries[f"{name}_regions"]["seconds_per_update"] / summaries[f"{name}_benchmark"]["seconds_per_update"],
        "same_adapters": summaries[f"{name}_regions"]["adapters_after_sha256"] == summaries[f"{name}_benchmark"]["adapters_after_sha256"]}
        for name in timing_summaries}
    expected_regions = {f"{kind}.{depth}" for depth in range(len(cases[0]["plan"]["actions"])) for kind in ("block", "attention", "mlp")}
    required_traces = [runs / f"{case['name']}_diagnostic" / filename for case in cases
                       for filename in ("steady_state_memory_snapshot.pickle.gz", "steady_state_allocation_lifetimes.jsonl.gz",
                                        "steady_state_requested_timeline.jsonl.gz", "tensor_events.jsonl", "region_events.jsonl")]
    from .policies import capability_path
    checks = {"correctness_gate_precondition": read_json(capability_path())["correctness_gate"] == "passed",
        "all_processes_passed": all(row["status"] == "passed" for row in summaries.values()),
        "one_workload_key": len(keys) == 1,
        "protocol_counts": len(calibration) == 14 and len(holdouts) == 10 and len(cases) == 24,
        "distinct_prediction_holdouts": len({tuple(case["plan"]["actions"]) for case in cases}) == 24,
        "all_required_lifetime_traces_exist": all(path.is_file() and path.stat().st_size > 0 for path in required_traces),
        "all_forward_regions_measured": expected_regions.issubset(original),
        "all_block_replays_measured": {f"block.{i}" for i in range(len(cases[0]["plan"]["actions"]))}.issubset(replay),
        "timing_events_drained": all(row["pending_events"] == row["open_module_scopes"] == 0 for row in timing_summaries.values()),
        "observed_shapes_stable": all(len(shapes) == 1 for row in timing_summaries.values() for shapes in row["shape_signatures"].values()),
        "observed_operator_counts_stable": all(row["same_aten_histogram"] for row in graph_probes.values()),
        "same_calibration_adapters": len(same_adapters) == 1,
        "holdout_numerics_match_reference": all(summaries[f"{case['name']}_{mode}"]["adapters_after_sha256"] ==
            summaries["keep_benchmark"]["adapters_after_sha256"] for case in holdouts for mode in ("benchmark", "diagnostic")),
        "region_instrumentation_preserves_adapters": all(row["same_adapters"] for row in instrumentation.values()),
        "copy_logs_complete": read_json(transfer_root / "training_offload/inventory.json")["diagnostics"]["runtime_policy"]["saved_tensors"]["copy_events_dropped"] == 0,
        "copy_events_join_allocator_saved_handles": all(row["all_observed_copies_join_saved_handles"] and
            row["host_intervals_and_payload_addresses_present"] for row in copy_joins.values()),
        "blocking_only": all(case["plan"]["copy_mode"] == "blocking" for case in cases)}
    passed = all(checks.values())
    result = {"schema_version": 1, "profile_gate": "passed" if passed else "failed", "created_at": utc_now(), "root": str(root),
        "scope": workload_scope(cfg),
        "checks": checks, "workload_key_sha256": workload["sha256"], "calibration": rows,
        "instrumentation": instrumentation, "transfers": transfers,
        "replay_cost_residuals": {name: row["heldout_residuals"] for name, row in replay.items() if name.startswith("block.")},
        "cost_classes_shared_across_depths": False, "reserved_holdout_policies": [case["name"] for case in holdouts],
        "holdout_measurements_used_to_fit_costs": False, "async_enabled": False,
        "async_gate": "Not enabled; the verified blocking implementation is the scoped backend.",
        "full_schedule_prediction_validated": False, "final_performance_claims": False}
    write_json(root / "profile_gate.json", result)
    if not passed:
        raise RuntimeError(f"profile_gate audit failed: {checks}")
    print(f"profile_gate passed for {workload_scope(cfg)}", flush=True)
    return {"profile_gate": result["profile_gate"], "workload_key_sha256": workload["sha256"]}
