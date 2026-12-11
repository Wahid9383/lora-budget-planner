"""Measured tuning, frozen selection and paired fresh-process repetitions."""

import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

from .benchmark_protocol import (FAMILIES, PROTOCOL_SEED, candidate_grid, classify_inventory,
    freeze_selection, paired_ratio, policy_key, repetition_order, runtime_policy, summarize_inventory)
from .config import ROOT, write_config
from .costs import measurement_source_hashes
from .io import file_sha256, read_json, utc_now, write_json
from .pipeline import StageFailure, StageTimeout, run_stage
from .planning import normalized_key
from .workload_protocol import workload_limits, workload_scope


class NativeRuns:
    def __init__(self, model, root):
        self.model, self.root = model, Path(root)
        self.limits = workload_limits(model["config"])
        self.root.mkdir(parents=True, exist_ok=True)

    def inventory(self, policy, budget, destination, warmup, measured, reference, deadline, purpose, reference_sequence=None):
        directory = self.root / destination
        cfg = copy.deepcopy(self.model["config"])
        cfg["train"]["budget_total_bytes"] = budget
        control = directory.parent / (directory.name+"_control")
        control.mkdir(parents=True)
        write_config(control / "config.yaml", cfg)
        write_json(control / "policy.json", policy)
        write_json(control / "manifest.json", {"created_at": utc_now(), "purpose": purpose,
            "config": cfg, "policy": policy, "warmup_updates": warmup, "measured_updates": measured,
            "measurement_sources": measurement_source_hashes(), "profile_fingerprint": self.model["profile_fingerprint"]})
        began = time.monotonic()
        outcome = "exited"
        try:
            run_stage("native", [sys.executable, "-m", "lora_budget.cli", "inventory", "--config", str(control / "config.yaml"),
                "--plan", str(control / "policy.json"), "--mode", "benchmark", "--warmup-updates", str(warmup),
                "--measured-updates", str(measured), "--output", str(directory)], control,
                self.limits.final_process_seconds if measured == 50 else self.limits.short_process_seconds, deadline)
        except StageFailure:
            outcome = "failed"
        except StageTimeout:
            outcome = "timeout"
        record = {"directory": str(directory), "policy": policy, "policy_key": policy_key(policy),
            "budget_total_bytes": budget, "purpose": purpose, "whole_process_seconds": time.monotonic()-began}
        if (directory / "inventory.json").exists():
            actual = read_json(directory / "inventory.json")
            key = read_json(directory / "workload_key.json")
            matches = normalized_key(key, self.model["config"]["train"]["budget_total_bytes"]) == self.model["profile_fingerprint"]
            status, checks = classify_inventory(actual, reference or actual["adapters_after_sha256"], matches, outcome == "exited")
            metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
            checks["same_actual_cap"] = read_json(directory / "budget.json")["budget_total_bytes"] == budget
            checks["same_input_sequence"] = reference_sequence is None or actual["input_block_sequence_fingerprint"] == reference_sequence
            checks["explicit_target_envelope"] = actual["memory"]["max_reserved_bytes"]+cfg["train"]["external_allowance_bytes"] <= budget
            if status == "passed" and not all(checks.values()):
                status = "rejected"
            record.update(status=status, checks=checks, metrics=summarize_inventory(actual, metrics, cfg),
                adapters_sha256=actual["adapters_after_sha256"], input_sequence_sha256=actual["input_block_sequence_fingerprint"],
                workload_key_sha256=key["sha256"])
        elif (directory / "failure.json").exists():
            record.update(read_json(directory / "failure.json"))
        else:
            record.update(status=outcome if outcome != "exited" else "failed", reason="No complete native measurement")
        write_json(control / "outcome.json", record)
        if record.get("status") == "incorrect" or record.get("checks", {}).get("workload_matches") is False:
            raise RuntimeError("Numerical or workload-key mismatch; stop before selecting policies")
        return record


def run(model_path, gate_path, budgets_path, output, allocation_deadline, status_callback=None):
    from .profiled_simulator import validate_model_sources

    model = read_json(model_path)
    limits = workload_limits(model["config"])
    validate_model_sources(model)
    gate = read_json(gate_path)
    if gate["plan_gate"] != "passed" or gate["profile_fingerprint"] != model["profile_fingerprint"] or gate["model_sha256"] != file_sha256(model_path):
        raise ValueError("The benchmark needs a passed plan gate for this exact model")
    root = Path(output)
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    budgets = read_json(budgets_path)["budgets"]
    blocks = len(model["regions"])
    reference15 = read_json(Path(model["profile_root"]) / "runs/keep_benchmark/inventory.json")
    reference = reference15["adapters_after_sha256"]
    native = NativeRuns(model, root)
    frozen = {"schema_version": 1, "created_at": utc_now(), "stage": "fixed_layout", "scope": workload_scope(model["config"]),
        "execution_limits": limits.to_dict(),
        "model_path": str(model_path), "model_sha256": file_sha256(model_path), "plan_gate_path": str(gate_path),
        "profile_fingerprint": model["profile_fingerprint"], "config": model["config"],
        "budgets": budgets, "budgets_path": str(budgets_path), "budgets_sha256": file_sha256(budgets_path),
        "budgets_reselected_after_timing": False, "candidate_slots_per_family_per_budget": 12,
        "thresholds_bytes": [256*1024, 2**20, 4*2**20], "warmup_updates": 10, "measured_updates": 50,
        "fresh_process_repetitions": 5, "randomization_seed": PROTOCOL_SEED,
        "endurance_principal_budget": "middle", "endurance_updates_after_warmup": 200,
        "endurance_families": ["J", "B5", "B6", "B4"], "same_plan_aliases_share_runs": True,
        "scope_exclusions": ["Grouped checkpoint segment sizes 2/4 unvalidated", "async/prefetch disabled",
            "Every additional shape requires its own correctness/profiles"]}
    grids = {}
    for name in ("tight", "middle", "loose"):
        grids[name] = candidate_grid(model, budgets[name]["budget_total_bytes"])
    frozen["candidate_grids"] = grids
    write_json(root / "frozen_protocol.json", frozen)
    # Check hardware before the first candidate. A CPU-only proposal is not
    # evidence that a profile can be deployed on a different allocation.
    run_stage("benchmark_preflight", [sys.executable, "scripts/check_placement.py", "--plan",
        str(Path(model_path).parent.parent / "plans/tight.json"), "--output", str(root / "preflight.json")],
        root / "preflight_control", 90, allocation_deadline, reserve_seconds=120)
    if status_callback:
        status_callback("tuning", root=str(root))
    tuning_deadline = min(allocation_deadline-limits.final_seconds-limits.endurance_seconds-limits.shutdown_seconds,
                          time.monotonic()+limits.tuning_seconds)
    tuning = {}
    for budget_id in ("tight", "middle", "loose"):
        grid = grids[budget_id]
        cell = {"family_candidates": {family: [policy_key(p) for p in values] for family, values in grid["families"].items()}, "runs": {}}
        tuning[budget_id] = cell
        for key, policy in grid["unique_policies"].items():
            print(f"tuning {budget_id} {key[:12]}", flush=True)
            cell["runs"][key] = native.inventory(policy, budgets[budget_id]["budget_total_bytes"],
                f"tuning/{budget_id}/{key[:12]}", 5, 10, reference, tuning_deadline, "bounded_tuning",
                reference_sequence=reference15["input_block_sequence_fingerprint"])
            write_json(root / "tuning.json", tuning)
    selection = freeze_selection(tuning)
    if not all(selection[name]["J"]["status"] == "selected" for name in selection):
        raise RuntimeError("No measured feasible joint candidate at every frozen budget")
    write_json(root / "selection.json", {"created_at": utc_now(), "selection": selection,
        "rule": "Fastest measured feasible tuning candidate per family; frozen before final repetitions"})
    order = repetition_order(selection)
    write_json(root / "repetition_order.json", order)
    if status_callback:
        status_callback("final_repetitions", unique_runs=len(order))
    final_deadline = min(allocation_deadline-limits.endurance_seconds-limits.shutdown_seconds,
                         time.monotonic()+limits.final_seconds)
    keep = runtime_policy(("KEEP",)*blocks)
    calibration_budget = model["config"]["train"]["budget_total_bytes"]
    reference60 = native.inventory(keep, calibration_budget, "references/KEEP_60", 10, 50, None,
        final_deadline, "Numerical_reference_above_reduced_budgets_not_feasible_competitor")
    if reference60["status"] != "passed":
        raise RuntimeError("60-update numerical reference failed")
    finals = []
    for item in order:
        key, budget_id, repetition = item["policy_key"], item["budget"], item["repetition"]
        policy = grids[budget_id]["unique_policies"][key]
        print(f"final repetition {repetition} {budget_id} {key[:12]}", flush=True)
        row = native.inventory(policy, budgets[budget_id]["budget_total_bytes"],
            f"final/{repetition}/{budget_id}/{key[:12]}", 10, 50, reference60["adapters_sha256"],
            final_deadline, "primary_fresh_process_repetition", reference_sequence=reference60["input_sequence_sha256"])
        row.update(item)
        finals.append(row)
        write_json(root / "final_runs.json", finals)
    if status_callback:
        status_callback("endurance_middle_budget")
    endurance_deadline = min(allocation_deadline-limits.shutdown_seconds, time.monotonic()+limits.endurance_seconds)
    endurance = _endurance(model, grids["middle"], selection["middle"], native, root, budgets["middle"]["budget_total_bytes"], endurance_deadline)
    summary = aggregate(frozen, selection, finals, endurance)
    summary["checks"]["all_tuning_trials_classified"] = all(
        row["status"] in ("passed", "oom", "over_budget") for cell in tuning.values() for row in cell["runs"].values())
    summary["benchmark_gate"] = "passed" if all(summary["checks"].values()) else "failed"
    summary["final_performance_evidence"] = summary["benchmark_gate"] == "passed"
    write_json(root / "benchmark_gate.json", summary)
    return summary


def _endurance(model, grid, selection, native, root, budget, deadline):
    keep = runtime_policy(("KEEP",)*len(model["regions"]))
    rows = {}
    def execute(policy, cap, identifier, reference=None):
        directory = root / f"endurance/{identifier}"
        control = directory.parent / (directory.name+"_control")
        control.mkdir(parents=True)
        cfg = copy.deepcopy(model["config"])
        cfg["train"]["budget_total_bytes"] = cap
        write_config(control / "config.yaml", cfg)
        write_json(control / "policy.json", policy)
        try:
            run_stage("endurance", [sys.executable, "-m", "lora_budget.endurance", "--config", str(control / "config.yaml"),
                "--plan", str(control / "policy.json"), "--output", str(directory)], control,
                workload_limits(model["config"]).endurance_process_seconds, deadline)
        except (StageFailure, StageTimeout):
            pass
        if not (directory / "summary.json").exists():
            return {"status": "failed", "directory": str(directory)}
        summary = read_json(directory / "summary.json")
        key = read_json(directory / "workload_key.json")
        checks = {**summary["checks"], "workload_matches": normalized_key(key, model["config"]["train"]["budget_total_bytes"]) == model["profile_fingerprint"],
                  "adapters_match_KEEP": reference is None or summary["adapters_after_sha256"] == reference}
        return {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
            "directory": str(directory), "adapters_sha256": summary["adapters_after_sha256"], "growth": summary["growth"]}
    reference = execute(keep, model["config"]["train"]["budget_total_bytes"], "KEEP_reference_210")
    if reference["status"] != "passed":
        raise RuntimeError("210-update numerical reference failed")
    for family in ("J", "B5", "B6", "B4"):
        key = selection[family]["policy_key"]
        if key is not None and key not in rows:
            rows[key] = execute(grid["unique_policies"][key], budget, key[:12], reference["adapters_sha256"])
    write_json(root / "endurance.json", {"principal_budget": "middle", "reference": reference, "policies": rows})
    return rows


def aggregate(protocol, selection, finals, endurance):
    cells, comparisons = {}, {}
    accepted = all(row["status"] == "passed" for row in finals)
    for budget, families in selection.items():
        cells[budget] = {}
        for family, selected in families.items():
            if selected["policy_key"] is None:
                cells[budget][family] = {"status": "no_measured_feasible_tuning_candidate"}
                continue
            runs = sorted([row for row in finals if row["budget"] == budget and row["policy_key"] == selected["policy_key"]],
                          key=lambda row: row["repetition"])
            valid = [row for row in runs if row["status"] == "passed"]
            complete = len(valid) == 5 and {row["repetition"] for row in valid} == set(range(5)) and len({row["directory"] for row in valid}) == 5
            accepted &= complete
            cells[budget][family] = {"status": "passed" if complete else "incomplete",
                "policy_key": selected["policy_key"], "run_directories": [row["directory"] for row in runs]}
            if complete:
                times = [row["metrics"]["seconds_per_update"] for row in valid]
                cells[budget][family].update(seconds_per_update_by_repetition=times,
                    median_seconds_per_update=statistics.median(times), process_repetitions=5,
                    worst_process_envelope_bytes=max(row["metrics"]["process_envelope_bytes"] for row in valid),
                    worst_sampled_process_peak_bytes=max(row["metrics"]["sampled_process_peak_bytes"] for row in valid),
                    median_forward_tokens_per_second=statistics.median(row["metrics"]["forward_tokens_per_second"] for row in valid),
                    median_supervised_tokens_per_second=statistics.median(row["metrics"]["supervised_tokens_per_second"] for row in valid))
        joint = cells[budget]["J"]
        baselines = [(name, row) for name, row in cells[budget].items() if name != "J" and row["status"] == "passed"]
        if joint["status"] == "passed" and baselines:
            best_name, best = min(baselines, key=lambda pair: pair[1]["median_seconds_per_update"])
            comparisons[budget] = {"best_feasible_baseline": best_name,
                "identical_policy": best["policy_key"] == joint["policy_key"],
                **paired_ratio(best["seconds_per_update_by_repetition"], joint["seconds_per_update_by_repetition"])}
    checks = {"five_accepted_fresh_process_repetitions_per_selected_policy": bool(finals) and accepted,
        "all_three_budgets_compared": len(comparisons) == 3,
        "endurance_passed": bool(endurance) and all(row["status"] == "passed" for row in endurance.values()),
        "joint_plan_passed_in_every_budget": all(cell["J"]["status"] == "passed" for cell in cells.values())}
    return {"schema_version": 1, "created_at": utc_now(), "benchmark_gate": "passed" if all(checks.values()) else "failed",
        "scope": protocol.get("scope", "seq512 microbatch1 accumulation4 eager blocking fixed-layout comparison only"),
        "checks": checks, "cells": cells, "comparisons": comparisons,
        "budgets": protocol["budgets"], "profile_fingerprint": protocol["profile_fingerprint"],
        "final_performance_evidence": all(checks.values()), "quality_evidence": False}
