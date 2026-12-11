"""Replayable plans and fresh-process validation under actual byte caps."""

import copy
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import ROOT, run_description, write_config
from .io import file_sha256, fingerprint, read_json, utc_now, write_json
from .profiled_planner import search
from .profiled_simulator import MIB, predict, validate_model_sources
from .pipeline import StageFailure, StageTimeout, run_stage
from .shape_protocol import packed_data_path
from .workload_protocol import workload_limits


def validate_profile_config(model, cfg, budget):
    if type(budget) is not int or budget <= model["external_allowance_bytes"]:
        raise ValueError("The explicit total budget must exceed the external allowance")
    normalized = copy.deepcopy(cfg)
    normalized["train"]["budget_total_bytes"] = model["config"]["train"]["budget_total_bytes"]
    if normalized != model["config"]:
        raise ValueError("Stale profile: configuration changed beyond the explicit allocator cap")


def normalized_key_record(key, calibration_budget):
    result = copy.deepcopy(key)
    result.pop("sha256", None)
    result["training"]["budget_total_bytes"] = calibration_budget
    return result


def normalized_key(key, calibration_budget):
    return fingerprint(normalized_key_record(key, calibration_budget))


def key_differences(actual, expected, calibration_budget):
    """Explain mismatches after removing only the explicitly allowed cap change."""
    differences = []
    def visit(actual, expected, path):
        if isinstance(actual, dict) and isinstance(expected, dict):
            for name in sorted(set(actual) | set(expected)):
                visit(actual.get(name), expected.get(name), f"{path}.{name}" if path else name)
        elif actual != expected:
            differences.append({"field": path, "actual": actual, "expected": expected})
    visit(normalized_key_record(actual, calibration_budget), normalized_key_record(expected, calibration_budget), "")
    return differences


def load_validated_model(path, validation_path):
    model, validation = read_json(path), read_json(validation_path)
    validate_model_sources(model)
    if (validation["status"] != "passed" or not all(validation["checks"].values()) or
            validation["model_sha256"] != file_sha256(path) or
            validation["profile_fingerprint"] != model["profile_fingerprint"]):
        raise ValueError("No matching passed prediction checks for this exact simulator")
    return model


def make_budgets(model, output):
    """Execution plan 11.2: Mmin + q*(M0-Mmin), rounded up once to 16 MiB."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    calibration = model["calibration_residuals"]
    m0 = next(row["measured_process_envelope_bytes"] for row in calibration if row["policy"] == "keep")
    seeds = {"keep", "checkpoint", "offload", "alternating", "mixed"}
    minimum = min(row["measured_process_envelope_bytes"] for row in calibration if row["policy"] in seeds)
    if m0-minimum <= 2*model["memory_margin_bytes"]:
        raise ValueError("Measured memory interval is too small relative to uncertainty")
    budgets = {name: {"budget_total_bytes": math.ceil((minimum+q*(m0-minimum))/(16*MIB))*(16*MIB), "q": q}
               for name, q in (("tight", .2), ("middle", .5), ("loose", .8))}
    record = {"schema_version": 1, "created_at": utc_now(), "profile_fingerprint": model["profile_fingerprint"],
        "rule": "execution_plan_11.2_Mmin_plus_q_range_rounded_up_16MiB", "M0_bytes": m0,
        "Mmin_observed_seed_bytes": minimum, "minimum_is_not_proven": True,
        "memory_margin_bytes": model["memory_margin_bytes"], "budgets": budgets,
        "scope": "development validation; final benchmark matrix still requires freezing"}
    write_json(output, record)
    return record


def create_plan(cfg, model_path, validation_path, budget_file, budget_id, output, width=32):
    model = load_validated_model(model_path, validation_path)
    budgets = read_json(budget_file)
    if budgets["profile_fingerprint"] != model["profile_fingerprint"]:
        raise ValueError("Budgets belong to a different workload")
    budget = budgets["budgets"][budget_id]["budget_total_bytes"]
    validate_profile_config(model, cfg, budget)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    description = run_description(cfg, "plan", created_at=utc_now(), profile_fingerprint=model["profile_fingerprint"],
        model_path=str(Path(model_path).resolve()), model_sha256=file_sha256(model_path),
        prediction_validation_path=str(Path(validation_path).resolve()), prediction_validation_sha256=file_sha256(validation_path),
        budget_file=str(Path(budget_file).resolve()), budget_file_sha256=file_sha256(budget_file), budget_id=budget_id,
        actual_validation_status="pending", correctness_status="runtime correctness passed; selected plans require adapter comparison",
        calibration_budget_total_bytes=model["config"]["train"]["budget_total_bytes"],
        calibration_cap_reuse_requires_fresh_execution=True, memory_margin_bytes=model["memory_margin_bytes"],
        host_limit_bytes=cfg["train"]["host_limit_bytes"], pinned_pool_limit_bytes=cfg["train"]["pinned_pool_limit_bytes"],
        allocator_cap_bytes=budget-model["external_allowance_bytes"], copy_mode="blocking", prefetch=False,
        excluded_actions=["CHECKPOINT_OFFLOAD", "asynchronous_copies", "prefetch"],
        final_performance_evidence=False)
    description["config"]["train"]["budget_total_bytes"] = budget
    description["config_fingerprint"] = fingerprint(description["config"])
    description["budget_total_bytes"] = budget
    write_json(output.with_suffix(".manifest.json"), description)
    result = search(model, budget, width=width)
    # Runtime policy is a separate strict schema understood by PolicyRuntime.
    from .policies import Plan
    previous = read_json(Path(model["profile_root"]) / "manifest.json")["cases"]
    seen = {tuple(case["plan"]["actions"]): case["split"] for case in previous}
    candidates = []
    for i, row in enumerate(result["shortlist"]):
        identifier = f"{budget_id}_{i:02d}_{fingerprint(row['actions'])[:10]}"
        policy = Plan(1, identifier, tuple(row["actions"])).validate(len(model["regions"]))
        candidates.append({"candidate_id": identifier, "runtime_policy": policy.to_dict(), "prediction": row,
                           "measured_validation": None, "correctness_status": "pending_capped_execution",
                           "profiled_split": seen.get(tuple(row["actions"])),
                           "unseen_policy_prediction": tuple(row["actions"]) not in seen})
    result.pop("shortlist")
    description.update(search=result, candidates=candidates,
        infeasibility=result["infeasibility"], model_holdout_protocol=model.get("holdout_protocol"))
    write_json(output, description)
    return {"plan": str(output), "budget_id": budget_id, "budget_total_bytes": budget,
            "candidates": len(candidates), "status": result["status"], "search_seconds": result["search_seconds"]}


def preflight_plan(plan_path, output):
    """Run in its own child process so the validator owns no CUDA context."""
    from .costs import workload_key
    from .environment import hardware_snapshot, probe_torch
    from .memory import enforce_budget
    from .model import seed_everything

    plan = read_json(plan_path)
    model = load_validated_model(plan["model_path"], plan["prediction_validation_path"])
    if (file_sha256(plan["model_path"]) != plan["model_sha256"] or
            file_sha256(plan["prediction_validation_path"]) != plan["prediction_validation_sha256"]):
        raise ValueError("Frozen model or prediction validation changed after planning")
    cfg = plan["config"]
    validate_profile_config(model, cfg, plan["budget_total_bytes"])
    budget = enforce_budget(cfg)
    seed_everything(cfg["seed"])
    key = workload_key(cfg, budget, hardware_snapshot(), probe_torch())
    actual = {"sha256": key.digest, **key.to_dict()}
    normalized = normalized_key(actual, plan["calibration_budget_total_bytes"])
    differences = key_differences(actual, model["workload_key"], plan["calibration_budget_total_bytes"])
    write_json(output, {"created_at": utc_now(), "actual_workload_key": actual,
        "normalized_calibration_key": normalized, "expected_calibration_key": model["profile_fingerprint"],
        "differences": differences,
        "status": "passed" if normalized == model["profile_fingerprint"] else "placement_or_runtime_mismatch"})
    if normalized != model["profile_fingerprint"]:
        raise ValueError(f"Reprofile this placement before planning: changed {[row['field'] for row in differences]}")
    return {"status": "passed", "profile_fingerprint": normalized}


def validate_plan(plan_path, output):
    """At most twelve fresh capped runs, preserving failures and frozen predictions."""
    plan, output = read_json(plan_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "manifest.json", {"created_at": utc_now(), "plan_path": str(Path(plan_path).resolve()),
        "plan_sha256": file_sha256(plan_path), "GPU_job": os.environ.get("SLURM_JOB_ID"),
        "warmup_updates": 5, "measured_updates": 10, "maximum_candidates": 12,
        "source": "development validation; not a repeated final benchmark"})
    cfg = plan["config"]
    limits = workload_limits(cfg)
    model = load_validated_model(plan["model_path"], plan["prediction_validation_path"])
    validate_profile_config(model, cfg, plan["budget_total_bytes"])
    if len(plan["candidates"]) > 12:
        raise ValueError("Validation allowance exceeded")
    reference = read_json(Path(model["profile_root"]) / "runs/keep_benchmark/inventory.json")["adapters_after_sha256"]
    config_path = output / "config.yaml"
    write_config(config_path, cfg)
    subprocess.run([sys.executable, "scripts/check_placement.py", "--plan", str(plan_path),
                    "--output", str(output / "preflight.json")], check=True)
    rows = []
    for candidate in plan["candidates"]:
        deadline = float(os.environ.get("LORA_BUDGET_DEADLINE", "inf"))
        if time.monotonic()+limits.short_process_seconds > deadline:
            write_json(output / "partial_validation.json", {"status": "insufficient_allocation_time", "rows": rows})
            raise RuntimeError("Insufficient remaining time for another fresh candidate process")
        identifier = candidate["candidate_id"]
        directory = output / "runs" / identifier
        policy_path = output / "policies" / f"{identifier}.json"
        write_json(policy_path, candidate["runtime_policy"])
        print(f"Validating {identifier} at {plan['budget_total_bytes']} total bytes", flush=True)
        argv = [sys.executable, "-m", "lora_budget.cli", "inventory", "--config", str(config_path),
            "--output", str(directory), "--mode", "benchmark", "--plan", str(policy_path),
            "--data", str(packed_data_path(cfg)), "--warmup-updates", "5", "--measured-updates", "10"]
        returncode, outcome = 0, "exited"
        try:
            run_stage(identifier, argv, output/"processes", limits.short_process_seconds, deadline)
        except StageFailure as error:
            returncode, outcome = error.returncode, "failed"
        except StageTimeout:
            returncode, outcome = 124, "timeout"
        prediction = candidate["prediction"]
        row = {"candidate_id": identifier, "runtime_policy": candidate["runtime_policy"],
            "prediction": prediction, "run_directory": str(directory), "returncode": returncode,
            "unseen_policy_prediction": candidate["unseen_policy_prediction"],
            "profiled_split": candidate["profiled_split"]}
        if (directory / "inventory.json").exists():
            actual = read_json(directory / "inventory.json")
            key = read_json(directory / "workload_key.json")
            same_key = normalized_key(key, plan["calibration_budget_total_bytes"]) == model["profile_fingerprint"]
            checks = {"native_run_passed": actual["status"] == "passed", "workload_matches": same_key,
                "adapters_bitwise_match_KEEP": actual["adapters_after_sha256"] == reference,
                "all_envelope_checks": actual["envelope"]["passed"],
                "candidate_exited_cleanly": returncode == 0}
            measured_peak = actual["memory"]["max_reserved_bytes"]+cfg["train"]["external_allowance_bytes"]
            row.update(status="passed" if all(checks.values()) else "rejected", checks=checks,
                measured_update_seconds=actual["seconds_per_update"], measured_process_envelope_bytes=measured_peak,
                measured_peak_allocated_bytes=actual["memory"]["max_allocated_bytes"],
                measured_pinned_bytes=actual["sampling"].get("peak_owned_pinned_pool_bytes", 0),
                time_relative_error=abs(prediction["predicted_update_seconds"]-actual["seconds_per_update"])/actual["seconds_per_update"],
                positive_memory_underprediction_bytes=max(0, measured_peak-prediction["predicted_process_peak_bytes"]))
        elif outcome == "timeout":
            row.update(status="timeout", reason="Candidate process exceeded its predeclared execution ceiling")
        elif (directory / "failure.json").exists():
            row.update(read_json(directory / "failure.json"))
        else:
            row.update(status="failed", reason="No complete measurement or classified failure artifact")
        rows.append(row)
        write_json(output / "partial_validation.json", {"status": "running", "rows": rows})
    passed = [row for row in rows if row["status"] == "passed"]
    winner = min(passed, key=lambda row: row["measured_update_seconds"]) if passed else None
    result = {"schema_version": 1, "created_at": utc_now(), "budget_id": plan["budget_id"],
        "budget_total_bytes": plan["budget_total_bytes"], "status": "passed" if winner else "no_measured_feasible_plan",
        "selected_candidate_id": winner["candidate_id"] if winner else None,
        "selected_runtime_policy": winner["runtime_policy"] if winner else None,
        "selected_measured_update_seconds": winner["measured_update_seconds"] if winner else None,
        "selected_measured_process_envelope_bytes": winner["measured_process_envelope_bytes"] if winner else None,
        "rows": rows, "final_performance_evidence": False,
        "selection_rule": "fastest measured feasible candidate among the bounded frozen shortlist"}
    write_json(output / "validation.json", result)
    return {key: value for key, value in result.items() if key != "rows"}
