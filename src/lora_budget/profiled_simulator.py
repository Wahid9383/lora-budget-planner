"""Blocking schedule model fitted exclusively to one profiled cohort.

This is an approximation of the allocator, not an allocator implementation.
Saved storage is unioned by allocation generation and shared boundary identity.
Local phase envelopes come from actual simultaneous allocation lifetimes. The
native reservation residual and a separate uncertainty margin are calibrated
against benchmark processes, whose timings have no allocator diagnostics.
"""

import copy
import gzip
import itertools
import json
import math
import pickle
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import ROOT
from .costs import measurement_source_hashes
from .io import file_sha256, fingerprint, read_json, utc_now, write_json
from .simulator import ACTIONS
from .trace import decode_metadata
from .pool_model import extract_pool_template, pool_costs

MIB = 2**20
GIB = 2**30
MODEL_SOURCES = ("profiled_simulator.py", "profiled_planner.py", "pool_model.py")


def block_index(name):
    match = re.fullmatch(r"(?:block|attention|mlp)\.(\d+)", name)
    return int(match[1]) if match else None


def union_storage(groups):
    """Multiple handles/owners of the same storage never create extra bytes."""
    result = {}
    for group in groups:
        for name, size in group.items():
            if name in result and result[name] != size:
                raise ValueError(f"Inconsistent size for shared storage {name}")
            result[name] = size
    return result


def nonnegative_fit(matrix, target):
    """Small deterministic NNLS by active-set enumeration (at most 6 columns)."""
    matrix, target = np.asarray(matrix, dtype=float), np.asarray(target, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] > 6 or not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise ValueError("Invalid bounded timing fit")
    best = (float(target @ target), np.zeros(matrix.shape[1]))
    for count in range(1, matrix.shape[1]+1):
        for columns in itertools.combinations(range(matrix.shape[1]), count):
            values = np.linalg.lstsq(matrix[:, columns], target, rcond=None)[0]
            if np.any(values < -1e-10):
                continue
            full = np.zeros(matrix.shape[1])
            full[list(columns)] = np.maximum(0, values)
            error = float(np.square(matrix @ full-target).sum())
            if error < best[0]:
                best = error, full
    return best[1].tolist()


def _json_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def extract_uniform(directory, blocks, update=5, microstep=1):
    """Compress one steady microstep; allocation IDs disambiguate reused pointers.

    The first and later microsteps have different gradient residency. A full
    gradient baseline is conservatively charged throughout this model. Startup
    and lazy optimizer creation are checked separately against recorded phases.
    """
    directory = Path(directory)
    pack = {row["handle"]: row for row in _json_lines(directory / "tensor_events.jsonl")
            if row["event"] == "pack"}
    attribution = read_json(directory / "steady_state_attribution.json")
    if attribution["history_errors"] or not attribution["all_common_event_checks_pass"]:
        raise ValueError("Cannot fit an incomplete/unreconciled lifetime trace")
    points = {row["point_id"]: row for row in read_json(directory / "common_time_points.json")}
    # These are our own trusted snapshots, produced by the gated local runtime.
    with gzip.open(directory / "steady_state_memory_snapshot.pickle.gz", "rb") as stream:
        snapshot = pickle.load(stream)
    events = snapshot["device_traces"][0]
    initial = snapshot["bfap_initial_segments"]
    initial_requested = sum(block.get("requested_size", block["size"]) for segment in initial
                            for block in segment["blocks"] if block["state"] == "active_allocated")
    grad_bytes = max(point["categories"]["adapter_gradients"] for point in attribution["common_points"])
    baseline = initial_requested+grad_bytes
    current_update, current_micro, stage = None, None, "pre"
    peaks, stage_bounds = defaultdict(int), {}
    live = initial_requested
    requested_by_address = {block["address"]: block.get("requested_size", block["size"])
        for segment in initial for block in segment["blocks"] if block["state"] == "active_allocated"}
    selected_start, selected_end = None, None
    backwards = False
    for index, event in enumerate(events):
        metadata = decode_metadata(event.get("user_metadata"))
        if metadata.get("kind") == "scope":
            current_update, current_micro = metadata.get("update"), metadata.get("microstep")
            phase, region = metadata.get("phase"), block_index(metadata.get("region", ""))
            if phase == "input_h2d":
                stage, backwards = "pre", False
            elif phase == "forward":
                stage = f"forward.{region}" if region is not None else (
                    "head" if metadata.get("region") in ("final_norm", "lm_head") else stage)
            elif phase == "loss":
                stage = "head"
            elif phase == "backward":
                backwards = True
                if region is not None:
                    stage = f"backward.{region}"
                elif not stage.startswith("backward."):
                    stage = "head"
            elif phase in ("optimizer", "zero_grad"):
                stage = phase
        elif metadata.get("kind") == "point":
            point = points.get(metadata.get("point_id"), {})
            current_update, current_micro = point.get("update", current_update), point.get("microstep", current_micro)
            if point.get("name") == "after_backward":
                stage, backwards = "cleanup", False
        elif metadata.get("kind") == "unpack" and backwards:
            region = block_index(pack.get(metadata.get("handle"), {}).get("region", ""))
            if region is not None:
                stage = f"backward.{region}"
        action = event["action"]
        if action == "alloc":
            live += event["size"]
            requested_by_address[event["addr"]] = event["size"]
        elif action == "free_requested":
            live -= requested_by_address.pop(event["addr"])
        selected = current_update == update and current_micro == microstep
        if selected:
            if selected_start is None:
                selected_start = index
            selected_end = index
            peaks[stage] = max(peaks[stage], live)
            stage_bounds.setdefault(stage, [index, index])[1] = index
    del snapshot, events
    expected = {f"{phase}.{i}" for phase in ("forward", "backward") for i in range(blocks)} | {"head"}
    if not expected.issubset(peaks):
        raise ValueError(f"Missing semantic phases in {directory}: {expected-set(peaks)}")
    outputs = {}
    for row in _json_lines(directory / "region_events.jsonl"):
        if row.get("event") != "output" or row["update"] != update or row["microstep"] != microstep:
            continue
        depth = block_index(row["name"]) if row["name"].startswith("block.") else None
        if row["name"] == "embedding" or depth is not None:
            for tensor in row["tensors"]:
                # Replays have no output when early stop throws. Original block
                # output is a full hidden-state boundary.
                outputs.setdefault(tensor["address"], set()).add(0 if depth is None else depth+1)
    rows = []
    for row in _json_lines(directory / "steady_state_allocation_lifetimes.jsonl.gz"):
        if row["owner"] and row["owner"]["category"] in (
                "frozen_weights", "adapters", "optimizer_state", "adapter_gradients"):
            continue
        if row["start_event"] < 0:
            continue  # Already charged in the baseline, including unknown allocations.
        if row["start_event"] > selected_end or (row["free_requested_event"] is not None and row["free_requested_event"] < selected_start):
            continue
        consumers = set()
        for handle in row["saved_handles"]:
            saved = pack.get(handle)
            if saved is None or (saved["update"], saved["microstep"]) != (update, microstep):
                continue
            depth = block_index(saved["region"])
            if depth is not None and saved["phase"] == "forward" and saved["saved_representation"] == "device":
                consumers.add(depth)
        if consumers:
            rows.append((row, consumers))
    retained = [{} for _ in range(blocks)]
    shared_ordinals = Counter()
    for row, consumers in sorted(rows, key=lambda pair: pair[0]["start_event"]):
        origin = block_index(row["scope"].get("region", ""))
        boundary = origin+1 if origin is not None else 0 if row["scope"].get("region") == "embedding" else None
        if boundary is not None and boundary in outputs.get(row["address"], set()):
            name = f"boundary.{boundary}"
        elif len(consumers) > 1:
            origin = row["scope"].get("region", "outside")
            key = f"shared.{origin}.{row['requested_bytes']}"
            shared_ordinals[key] += 1
            name = f"{key}.{shared_ordinals[key]}"
        else:
            depth = next(iter(consumers))
            name = f"local.{depth}.{row['id']}"
        for depth in consumers:
            retained[depth][name] = row["requested_bytes"]
    # Envelope residuals use common live allocation peaks, with other retained
    # storage removed at that same phase. They are not sums of category maxima.
    forward, backward = [], []
    for i in range(blocks):
        before = sum(union_storage(retained[:i]).values())
        remaining = sum(union_storage(retained[:i+1]).values())
        forward.append(max(0, peaks[f"forward.{i}"]-baseline-before))
        backward.append(max(0, peaks[f"backward.{i}"]-baseline-remaining))
    head = max(0, peaks["head"]-baseline-sum(union_storage(retained).values()))
    return {"baseline_requested_bytes": baseline, "gradient_baseline_bytes": grad_bytes,
            "retained": retained, "forward_increment_bytes": forward,
            "backward_increment_bytes": backward, "head_increment_bytes": head,
            "observed_phase_peaks": dict(peaks), "stage_event_bounds": stage_bounds,
            "template_update": update, "template_microstep": microstep,
            "allocation_generation_count": attribution["allocation_generations"]}


def validate_model_sources(model):
    expected = model["workload_key"]["runtime"]
    if expected["source_sha256"] != measurement_source_hashes():
        raise ValueError("Stale profile: measured training sources changed")
    if expected["environment_lock_sha256"] != file_sha256(ROOT / "environment.lock.json"):
        raise ValueError("Stale profile: environment lock changed")
    if set(model.get("model_source_sha256", {})) != set(MODEL_SOURCES):
        raise ValueError("Incomplete fitted model source identity")
    for name, digest in model["model_source_sha256"].items():
        if file_sha256(ROOT / "src/lora_budget" / name) != digest:
            raise ValueError("Fitted simulator/search source changed; refit and revalidate")
    for name, digest in model.get("input_sha256", {}).items():
        if file_sha256(Path(model["profile_root"]) / name) != digest:
            raise ValueError("profile input changed after fitting")


def timing_features(model, actions, pool=None):
    replay = sum(model["regions"][i]["replay_seconds"] for i, action in enumerate(actions) if action == "CHECKPOINT")
    copies = ((pool or pool_costs(model, actions))["copy_seconds"] if "pool_model" in model else
              sum(model["regions"][i]["copy_seconds"] for i, action in enumerate(actions) if action == "OFFLOAD"))
    return [replay, actions.count("CHECKPOINT")/len(actions), copies,
            actions.count("OFFLOAD")/len(actions), int("OFFLOAD" in actions)]


def predict(model, actions, budget_bytes=None, margin_bytes=None):
    """Serial schedule plus simultaneous storage unions for the fixed workload."""
    actions = tuple(actions)
    n = len(model["regions"])
    if len(actions) != n or any(action not in ACTIONS for action in actions):
        raise ValueError("One validated blocking action per profiled decoder block is required")
    if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes <= 0):
        raise ValueError("Budget must be an explicit positive byte count")
    templates = model["memory_templates"]
    chosen = [templates[action]["retained"][i] for i, action in enumerate(actions)]
    baseline = model["baseline_requested_bytes"]
    points = []
    def point(phase, depth, owners, extra):
        storage = union_storage(owners)
        live = baseline+sum(storage.values())+extra
        points.append({"phase": phase, "region": depth, "live_requested_bytes": live,
            "persistent_and_conservative_gradient_baseline_bytes": baseline,
            "retained_unique_bytes": sum(storage.values()), "phase_increment_bytes": extra,
            "saved_regions": tuple(range(depth)) if phase == "forward" else tuple(range(depth+1)) if phase == "backward" else tuple(range(n)),
            "shared_storage_count": sum(name.startswith(("boundary.", "shared.")) for name in storage)})
    for i, action in enumerate(actions):
        point("forward", i, chosen[:i], templates[action]["forward_increment_bytes"][i])
    point("head_loss_backward", n-1, chosen, model["head_increment_bytes"])
    for i in reversed(range(n)):
        point("backward", i, chosen[:i+1], templates[actions[i]]["backward_increment_bytes"][i])
    point("optimizer_and_zero_grad", -1, [], model["optimizer_increment_bytes"])
    point("startup_placement", -1, [], max(0, model["startup_requested_bytes"]-baseline))
    bottleneck = max(points, key=lambda row: row["live_requested_bytes"])
    live = bottleneck["live_requested_bytes"]
    reserved = math.ceil((live+model["reservation_residual_bytes"])/(2*MIB))*(2*MIB)
    process = reserved+model["external_allowance_bytes"]
    # Every saved handle owns its own host buffer even when GPU storage aliases.
    pool = pool_costs(model, actions) if "pool_model" in model else None
    pin_counts = Counter()
    if pool is None:
        for i, action in enumerate(actions):
            if action == "OFFLOAD":
                pin_counts.update(model["regions"][i]["pinned_buffers"])
    pinned = pool["owned_bytes"] if pool is not None else sum(int(key.split(":")[-1])*count for key, count in pin_counts.items())
    host = model["host_baseline_bytes"]+pinned+model["host_margin_bytes"]
    features = timing_features(model, actions, pool)
    # Fitted nonnegative coefficients reconcile CUDA replay and blocking-copy
    # costs with native wall time and host hook overhead. No overlap is assumed.
    timing = model["timing"]
    additions = [x*y for x, y in zip(features, timing["coefficients"])]
    seconds = timing["baseline_seconds"]+sum(additions)
    margin = model["memory_margin_bytes"] if margin_bytes is None else margin_bytes
    violations = []
    if budget_bytes is not None and process+margin > budget_bytes:
        violations.append("gpu_budget")
    if pinned > model["config"]["train"]["pinned_pool_limit_bytes"]:
        violations.append("pinned_pool")
    # Existing GPU templates describe uniform pool saturation. A different
    # saturated mixture can change which source storages remain on device.
    # Exclude that unvalidated case from search instead of assuming additivity.
    if pool and pool["pool_bound_activated"] and any(action != "OFFLOAD" for action in actions):
        violations.append("mixed_pool_saturation_GPU_template_unvalidated")
    if host > model["config"]["train"]["host_limit_bytes"]:
        violations.append("host_memory")
    # Component completion times form a serial schedule. Region ordering and
    # retained storage determine memory; calibrated overhead does not alter it.
    schedule, clock = [], 0.0
    def operation(phase, duration, region=None, microstep=None):
        nonlocal clock
        schedule.append({"phase": phase, "region": region, "microstep": microstep,
                         "start_seconds": clock, "end_seconds": clock+duration})
        clock += duration
    if timing.get("physical_costs_anchored"):
        accumulation = model["config"]["train"]["accumulation"]
        forwards = [row["forward_seconds"] for row in model["regions"]]
        forward_total = accumulation*sum(forwards)
        if forward_total >= timing["baseline_seconds"]:
            raise ValueError("Native baseline cannot cover the measured original forward ranges")
        # Only total native KEEP wall time is measured here. Its remainder is
        # distributed across unprofiled backward/outside phases for ordering;
        # this distribution is explicitly not a per-phase timing measurement.
        remainder_share = (timing["baseline_seconds"]-forward_total)/(accumulation*(n+2)+1)
        operation("offload_global_hooks", additions[4])
        for micro in range(accumulation):
            operation("embedding_and_forward_setup", remainder_share, microstep=micro)
            for i, action in enumerate(actions):
                operation("forward", forwards[i], i, micro)
                if action == "OFFLOAD":
                    operation("D2H", (pool["D2H_seconds_by_region"][i] if pool else model["regions"][i]["D2H_seconds"])/accumulation, i, micro)
                    operation("offload_forward_host_overhead", timing["coefficients"][3]/n/accumulation/2, i, micro)
            operation("head_loss_backward", remainder_share, microstep=micro)
            for i in reversed(range(n)):
                if actions[i] == "CHECKPOINT":
                    operation("replay", model["regions"][i]["replay_seconds"]/accumulation, i, micro)
                    operation("checkpoint_host_overhead", timing["coefficients"][1]/n/accumulation, i, micro)
                elif actions[i] == "OFFLOAD":
                    operation("H2D", (pool["H2D_seconds_by_region"][i] if pool else model["regions"][i]["H2D_seconds"])/accumulation, i, micro)
                    operation("offload_backward_host_overhead", timing["coefficients"][3]/n/accumulation/2, i, micro)
                operation("backward", remainder_share, i, micro)
        operation("optimizer_and_zero_grad", remainder_share)
        if not math.isclose(clock, seconds, rel_tol=1e-10):
            raise RuntimeError("Serial schedule completion does not equal predicted update time")
    else:
        for phase, duration in [("native_KEEP_update", timing["baseline_seconds"]), *zip(timing["feature_names"], additions)]:
            operation(phase, duration)
    return {"actions": actions, "predicted_update_seconds": seconds,
        "predicted_peak_requested_bytes": live, "predicted_peak_reserved_bytes": reserved,
        "predicted_process_peak_bytes": process, "memory_margin_bytes": margin,
        "predicted_pinned_bytes": pinned, "predicted_host_bytes": host,
        "pool_eligible_demand_bytes": pool["eligible_demand_bytes"] if pool else pinned,
        "pool_bound_activated": pool["pool_bound_activated"] if pool else False,
        "budget_total_bytes": budget_bytes, "feasible": budget_bytes is not None and not violations,
        "violations": violations, "bottleneck": bottleneck, "memory_points": points, "schedule": schedule,
        "scope": "fitted_fixed_shape_blocking_phase_envelope_approximation"}


def fit(profile, output):
    """Never read the ten prediction holdout measurements while fitting."""
    profile, output = Path(profile).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    gate, manifest, table = [read_json(profile / name) for name in ("profile_gate.json", "manifest.json", "cost_table.json")]
    if gate["profile_gate"] != "passed" or not all(gate["checks"].values()):
        raise ValueError("A passed, complete profile is required")
    if len(table["calibration_policies"]) != 14 or len(table["prediction_holdout_policies"]) != 10:
        raise ValueError("The frozen 14/10 calibration/holdout protocol is required")
    key = read_json(profile / "runs/keep_benchmark/workload_key.json")
    if key["sha256"] != table["workload_key_sha256"] or key["sha256"] != gate["workload_key_sha256"]:
        raise ValueError("Profile fingerprints do not match")
    cfg = manifest["config"]
    cases = {case["name"]: case for case in manifest["cases"]}
    n = len(cases["keep"]["plan"]["actions"])
    model = {"schema_version": 3, "created_at": utc_now(), "status": "fitted_unvalidated",
        "profile_root": str(profile), "profile_fingerprint": key["sha256"], "workload_key": key,
        "config": cfg, "external_allowance_bytes": cfg["train"]["external_allowance_bytes"],
        "calibration_policies": table["calibration_policies"],
        "prediction_holdout_policies": table["prediction_holdout_policies"],
        "holdout_measurements_used_for_fit": False,
        "holdout_protocol": "ten reserved policies, predicted before their measurements are read; fresh capped plan runs follow",
        "memory_templates": {}, "regions": [],
        "reservation_residual_bytes": 0, "memory_margin_bytes": 256*MIB,
        "host_margin_bytes": 128*MIB, "model_source_sha256": {
            name: file_sha256(ROOT / "src/lora_budget" / name) for name in MODEL_SOURCES}}
    validate_model_sources(model)
    runs = profile / "runs"
    for family, action in (("keep", "KEEP"), ("checkpoint", "CHECKPOINT"), ("offload", "OFFLOAD")):
        print(f"Extracting {family} lifetime template", flush=True)
        model["memory_templates"][action] = extract_uniform(runs / f"{family}_diagnostic", n)
    templates = model["memory_templates"]
    model["baseline_requested_bytes"] = max(row["baseline_requested_bytes"] for row in templates.values())
    model["head_increment_bytes"] = max(row["head_increment_bytes"] for row in templates.values())
    model["optimizer_increment_bytes"] = max(max(0, row["observed_phase_peaks"].get("optimizer", 0)-row["baseline_requested_bytes"])
                                              for row in templates.values())
    startup = read_json(runs / "keep_diagnostic/startup_attribution.json")
    model["startup_requested_bytes"] = max(row["snapshot_requested_bytes"] for row in startup["common_points"]
                                           if row["name"] in ("before_model_load", "after_gpu_placement"))
    copies = read_json(runs / "offload_benchmark/activation_transfer_events.json")
    copies = [row for row in copies if row["update"] == 6]
    accumulation = cfg["train"]["accumulation"]
    model["pool_model"] = extract_pool_template(runs/"keep_diagnostic/tensor_events.jsonl", n)
    model["pool_model"]["transfer_seconds_by_bytes"] = {
        direction: table["transfers"][direction]["primary_model"]["by_bytes_seconds"] for direction in ("D2H", "H2D")}
    for i in range(n):
        events = [row for row in copies if row["region"] == f"block.{i}"]
        pin_counts = Counter(f"{row['dtype']}:{row['bytes']}" for row in events if row["direction"] == "D2H")
        if any(count % accumulation for count in pin_counts.values()):
            raise ValueError("Copy shapes/counts changed between microsteps")
        model["regions"].append({"name": f"block.{i}",
            "forward_seconds": table["original_region_costs"][f"block.{i}"]["median_seconds"],
            "replay_seconds": accumulation*table["replay_region_costs"][f"block.{i}"]["median_seconds"],
            "copy_seconds": sum(table["transfers"][row["direction"]]["primary_model"]["by_bytes_seconds"][str(row["bytes"])] for row in events),
            **{direction+"_seconds": sum(table["transfers"][direction]["primary_model"]["by_bytes_seconds"][str(row["bytes"])]
                for row in events if row["direction"] == direction) for direction in ("D2H", "H2D")},
            "pinned_buffers": {key: count//accumulation for key, count in pin_counts.items()}})
    native = {name: read_json(runs / f"{name}_benchmark/inventory.json") for name in table["calibration_policies"]}
    for name, row in native.items():
        if row["status"] != "passed" or read_json(runs / f"{name}_benchmark/workload_key.json")["sha256"] != key["sha256"]:
            raise ValueError("Calibration run failed or has a stale workload key")
    pool_checks = []
    for name, row in native.items():
        projected = pool_costs(model, cases[name]["plan"]["actions"])
        expected = row["sampling"].get("peak_owned_pinned_pool_bytes", 0)
        after, before = row.get("runtime_after_timed_block"), row.get("runtime_after_warmup")
        after = after["saved_tensors"]["counts"] if after else {}
        before = before["saved_tensors"]["counts"] if before else {}
        counters = {key: projected[key+"_per_update"]*row["measured_updates"] == after.get(key, 0)-before.get(key, 0)
                    for key in ("D2H_bytes", "H2D_bytes", "D2H_count", "H2D_count")}
        pool_checks.append({"policy": name, "predicted_bytes": projected["owned_bytes"], "measured_bytes": expected,
                            "cumulative_transfer_deltas_match": counters,
                            "matches": projected["owned_bytes"] == expected and all(counters.values())})
    model["pool_model"]["calibration_checks"] = pool_checks
    if not all(row["matches"] for row in pool_checks):
        write_json(output/"pool_calibration_failure.json", pool_checks)
        raise ValueError("Ordered pool model failed calibration; do not open holdouts or select plans")
    baseline_seconds = native["keep"]["seconds_per_update"]
    features = [timing_features(model, tuple(cases[name]["plan"]["actions"])) for name in native]
    target = [native[name]["seconds_per_update"]-baseline_seconds-row[0]-row[2] for name, row in zip(native, features)]
    overhead = nonnegative_fit([[row[1], row[3], row[4]] for row in features], target)
    model["timing"] = {"baseline_seconds": baseline_seconds,
        "feature_names": ["measured_replay", "checkpoint_host_overhead", "measured_blocking_copies", "offload_per_block_overhead", "offload_global_hooks"],
        "coefficients": [1., overhead[0], 1., overhead[1], overhead[2]],
        "physical_costs_anchored": True,
        "fit": "Measured replay and blocking copy coefficients fixed at one; nonnegative native host-overhead fit; no overlap",
        "baseline_phase_distribution": "Measured original forward ranges; remaining native KEEP total shared across unprofiled backward/outside phases for ordering only"}
    model["host_baseline_bytes"] = max(row["sampling"]["parent_rss_peak_bytes"]+row["sampling"]["worker_rss_sum_peak_bytes"]-
                                         row["sampling"].get("peak_owned_pinned_pool_bytes", 0) for row in native.values())
    calibration = []
    for name, row in native.items():
        result = predict(model, cases[name]["plan"]["actions"])
        model["reservation_residual_bytes"] = max(model["reservation_residual_bytes"],
            row["memory"]["max_reserved_bytes"]-result["predicted_peak_requested_bytes"])
    underprediction = 0
    for name, row in native.items():
        result = predict(model, cases[name]["plan"]["actions"])
        measured = row["memory"]["max_reserved_bytes"]+model["external_allowance_bytes"]
        underprediction = max(underprediction, measured-result["predicted_process_peak_bytes"])
        calibration.append({"policy": name, "predicted_update_seconds": result["predicted_update_seconds"],
            "measured_update_seconds": row["seconds_per_update"],
            "time_relative_error": abs(result["predicted_update_seconds"]-row["seconds_per_update"])/row["seconds_per_update"],
            "predicted_process_peak_bytes": result["predicted_process_peak_bytes"], "measured_process_envelope_bytes": measured,
            "predicted_pinned_bytes": result["predicted_pinned_bytes"],
            "measured_pinned_bytes": row["sampling"].get("peak_owned_pinned_pool_bytes", 0)})
    model["memory_margin_bytes"] = max(256*MIB, max(0, underprediction)+128*MIB)
    model["calibration_residuals"] = calibration
    model["input_sha256"] = {name: file_sha256(profile / name) for name in (
        "manifest.json", "cost_table.json", "profile_gate.json", "runs/keep_diagnostic/tensor_events.jsonl")}
    model["limitations"] = ["Phase workspace envelopes approximate allocation order within regions",
        "Full gradient baseline conservatively charged throughout each microstep",
        "Shared storage unions are explicit; boundary changes can leave residual interactions",
        "Fixed-shape blocking backend only; no async, compiler or arbitrary-graph model",
        "Pool admission models forward-live saved handles; early-release/dynamic pack order is unsupported",
        "Mixed policies that saturate the pool are excluded from model search until GPU fallback lifetimes are validated",
        "GPU identity, CPU placement and runtime hashes must match before measured plan validation",
        "Changing the allocator cap requires a fresh validation at that cap",
        "Single-process calibration is development evidence, not final repeated performance",
        "Startup placement is profiled; first optimizer workspace is covered by calibration/margin and must pass fresh capped execution"]
    source = output / "source_snapshot"
    source.mkdir()
    for name in MODEL_SOURCES:
        (source / name).write_bytes((ROOT / "src/lora_budget" / name).read_bytes())
    write_json(output / "model.json", model)
    write_json(output / "fit_manifest.json", {"created_at": utc_now(), "model_sha256": file_sha256(output / "model.json"),
        "profile_fingerprint": key["sha256"], "holdouts_opened": False, "calibration_residuals": calibration})
    return model


def validate_holdouts(model_path, output):
    """Evaluate frozen predictions without updating coefficients or the margin."""
    model = read_json(model_path)
    validate_model_sources(model)
    profile = Path(model["profile_root"])
    manifest = read_json(profile / "manifest.json")
    cases = {case["name"]: case for case in manifest["cases"]}
    rows = []
    # Write all predictions before opening the first holdout measurement.
    predictions = {name: predict(model, cases[name]["plan"]["actions"]) for name in model["prediction_holdout_policies"]}
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "frozen_predictions.json", {"created_at": utc_now(), "model_sha256": file_sha256(model_path),
                                                  "predictions": predictions})
    for name, prediction in predictions.items():
        directory = profile / f"runs/{name}_benchmark"
        actual, key = read_json(directory / "inventory.json"), read_json(directory / "workload_key.json")
        if actual["status"] != "passed" or key["sha256"] != model["profile_fingerprint"]:
            raise ValueError("Holdout failed or belongs to another workload")
        measured = actual["memory"]["max_reserved_bytes"]+model["external_allowance_bytes"]
        rows.append({"policy": name, "predicted_update_seconds": prediction["predicted_update_seconds"],
            "measured_update_seconds": actual["seconds_per_update"],
            "time_relative_error": abs(prediction["predicted_update_seconds"]-actual["seconds_per_update"])/actual["seconds_per_update"],
            "predicted_process_peak_bytes": prediction["predicted_process_peak_bytes"],
            "measured_process_envelope_bytes": measured,
            "positive_memory_underprediction_bytes": max(0, measured-prediction["predicted_process_peak_bytes"]),
            "predicted_pinned_bytes": prediction["predicted_pinned_bytes"],
            "measured_pinned_bytes": actual["sampling"].get("peak_owned_pinned_pool_bytes", 0),
            "predicted_host_bytes": prediction["predicted_host_bytes"],
            "measured_host_bytes": actual["sampling"]["parent_rss_peak_bytes"]+actual["sampling"]["worker_rss_sum_peak_bytes"]})
    median_error = statistics.median(row["time_relative_error"] for row in rows)
    checks = {"ten_reserved_holdouts": len(rows) == 10,
        "median_time_error_at_most_15_percent": median_error <= .15,
        "memory_underprediction_covered_by_frozen_margin": all(row["positive_memory_underprediction_bytes"] <= model["memory_margin_bytes"] for row in rows),
        "pinned_pool_predictions_match": all(row["predicted_pinned_bytes"] == row["measured_pinned_bytes"] for row in rows),
        "host_predictions_cover_samples": all(row["predicted_host_bytes"] >= row["measured_host_bytes"] for row in rows)}
    result = {"schema_version": 1, "created_at": utc_now(), "status": "passed" if all(checks.values()) else "failed",
        "plan_gate": "pending_GPU_plan_validation", "checks": checks, "model_sha256": file_sha256(model_path),
        "model_path": str(Path(model_path).resolve()), "profile_fingerprint": model["profile_fingerprint"],
        "median_time_relative_error": median_error,
        "maximum_memory_underprediction_bytes": max(row["positive_memory_underprediction_bytes"] for row in rows),
        "frozen_memory_margin_bytes": model["memory_margin_bytes"], "rows": rows,
        "holdout_used_for_refit": False, "holdout_protocol": model.get("holdout_protocol", "original_blind_validation"),
        "fresh_GPU_predictions_required": True, "final_performance_evidence": False}
    write_json(output / "validation.json", result)
    return result
