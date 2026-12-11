"""The calibration matrix and sealed mixed-policy holdouts."""

import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ROOT, run_description
from .data import local_inputs
from .io import file_sha256, git_identity, read_json, utc_now, write_json
from .policies import Plan, capability_path, resolve_plan, uniform_plan


@dataclass(frozen=True)
class PolicyCase:
    name: str
    split: str
    plan: Plan
    purpose: str

    def to_dict(self):
        return asdict(self)


def policy_cases(blocks):
    if blocks < 12:
        raise ValueError("This first matrix requires at least twelve decoder blocks")
    cases = [PolicyCase(name, "calibration", uniform_plan(name, blocks), "full_policy_reference")
             for name in ("keep", "checkpoint", "offload", "alternating", "mixed")]
    for depth in (0, blocks // 2, blocks - 1):
        for action in ("CHECKPOINT", "OFFLOAD"):
            actions = ["KEEP"] * blocks
            actions[depth] = action
            name = f"single_{action.lower()}_{depth:02d}"
            cases.append(PolicyCase(name, "calibration", Plan(1, name, tuple(actions)).validate(blocks),
                                    "single_action_interaction"))
    structured = {
        "checkpoint_prefix_offload_suffix": tuple("CHECKPOINT" if i < blocks // 2 else "OFFLOAD" for i in range(blocks)),
        "offload_every_fourth": tuple("OFFLOAD" if i % 4 == 1 else "KEEP" for i in range(blocks)),
        "checkpoint_middle": tuple("CHECKPOINT" if blocks // 4 <= i < 3 * blocks // 4 else "KEEP" for i in range(blocks)),
    }
    cases += [PolicyCase(name, "calibration", Plan(1, name, actions).validate(blocks), "structured_interaction")
              for name, actions in structured.items()]
    seen = {case.plan.actions for case in cases}
    if len(seen) != len(cases):
        raise ValueError("Calibration policies must be distinct")
    rng = random.Random(20261106)
    for index in range(10):
        while True:
            actions = tuple(rng.choice(("KEEP", "CHECKPOINT", "OFFLOAD")) for _ in range(blocks))
            if actions not in seen and all(actions.count(action) >= 2 for action in ("KEEP", "CHECKPOINT", "OFFLOAD")):
                break
        name = f"holdout_{index:02d}"
        seen.add(actions)
        cases.append(PolicyCase(name, "prediction_holdout", Plan(1, name, actions).validate(blocks),
                                "full_schedule_prediction_only"))
    assert len(cases) == len(seen) == 24
    return cases


def describe_matrix(cfg):
    model, _ = local_inputs(cfg)
    cases = policy_cases(read_json(model / "config.json")["num_hidden_layers"])
    history_scale=max(1,(cfg["train"]["accumulation"]+3)//4)
    return {"cases": [case.to_dict() for case in cases], "calibration_policies": 14,
            "prediction_holdout_policies": 10, "diagnostic_processes": 24, "benchmark_processes": 24,
            "region_timing_processes": 4, "warmup_updates": 5, "measured_updates": 10,
            "graph_probe_processes": 4,
            "preflight": {"policy": "mixed", "warmup_updates": 1, "measured_updates": 1,
                          "purpose": "instrumentation_only_excluded_from_fits"},
            "allocator_history_entries_per_window": 1500000*history_scale, "artifact_ceiling_bytes": 60 * 2**30*history_scale,
            "copy_mode": "blocking", "async_enabled": False, "final_performance_evidence": False}


def run_matrix(cfg, config_path, output):
    resolve_plan(cfg, "mixed")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    description = describe_matrix(cfg)
    write_json(output / "manifest.json", run_description(cfg, "profile_matrix", created_at=utc_now(),
        **description, git=git_identity(ROOT),
        policy_capability_sha256=file_sha256(capability_path()),
        fit_protocol="In-workload per-size transfer medians and per-depth replay medians; every fifth measured update is held out.",
        prediction_holdout_contract="prediction holdouts are never used to fit transfer, replay or schedule models."))
    plans = output / "plans"
    for case in description["cases"]:
        write_json(plans / f"{case['name']}.json", case["plan"])
    records, stage = [], "preflight"
    def status(state, **extra):
        write_json(output / "pipeline_status.json", {"status": state, "stage": stage, "at": utc_now(), **extra})
    def invoke(name, mode, plan, warmup=5, measured=10):
        nonlocal stage
        stage = name
        status("running", completed_processes=len(records))
        deadline = os.environ.get("LORA_BUDGET_DEADLINE")
        reserve = 360 if mode == "diagnostic" else 180
        if deadline and float(deadline) - time.monotonic() < reserve:
            raise RuntimeError("Insufficient allocation time for the next complete process; preserve completed runs")
        occupied = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if occupied > description["artifact_ceiling_bytes"] or shutil.disk_usage(output).free < 8 * 2**30:
            raise RuntimeError("Profile collection exceeded its storage ceiling or free-space reserve")
        print(f"Starting {name}", flush=True)
        began = time.perf_counter()
        destination = output / "runs" / name
        with (output / f"{name}.out").open("w") as stream:
            subprocess.run([sys.executable, "-m", "lora_budget.cli", "inventory", "--config", str(config_path),
                "--mode", mode, "--plan", str(plans / f"{plan}.json"), "--warmup-updates", str(warmup),
                "--measured-updates", str(measured), "--max-history", str(description["allocator_history_entries_per_window"]),
                "--output", str(destination)], stdout=stream, stderr=subprocess.STDOUT, check=True)
        inventory = read_json(destination / "inventory.json")
        if inventory["status"] != "passed":
            raise RuntimeError(f"Inventory failed for {name}")
        records.append({"name": name, "mode": mode, "plan": plan, "path": str(destination),
                        "full_process_seconds": time.perf_counter() - began})
        write_json(output / "process_runs.json", records)
    try:
        invoke("preflight_mixed", "diagnostic", "mixed", warmup=1, measured=1)
        from .profile_report import audit_copy_lifetime_join, aten_histogram
        joined = audit_copy_lifetime_join(output / "runs/preflight_mixed")
        write_json(output / "preflight_copy_join.json", joined)
        if not joined["all_observed_copies_join_saved_handles"] or not joined["host_intervals_and_payload_addresses_present"]:
            raise RuntimeError("Preflight copy/lifetime join failed")
        # Recalibrate on this GPU and placement. Prior pilot costs supply only
        # activation sizes; none of its coefficients are silently reused.
        stage = "transfers"
        status("running")
        with (output / "transfers.out").open("w") as stream:
            subprocess.run([sys.executable, "-m", "lora_budget.cli", "profile", "--config", str(config_path),
                            "--stage", "transfers", "--output", str(output / "transfers")],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        # All numeric region costs come from light event timing, separate from
        # allocation histories. Each has a matched uninstrumented benchmark.
        for family in ("keep", "checkpoint", "offload", "mixed"):
            invoke(f"{family}_benchmark", "benchmark", family)
            invoke(f"{family}_regions", "regions", family)
        for family in ("keep", "checkpoint"):
            invoke(f"{family}_graph_a", "trace", family, warmup=1, measured=1)
            invoke(f"{family}_graph_b", "trace", family, warmup=2, measured=1)
            left = aten_histogram(output / f"runs/{family}_graph_a/diagnostic_trace.json")
            right = aten_histogram(output / f"runs/{family}_graph_b/diagnostic_trace.json")
            if not left or left != right:
                raise RuntimeError(f"Observed operator counts differ for {family}; investigate before the full matrix")
        for case in description["cases"]:
            name = case["name"]
            if name not in ("keep", "checkpoint", "offload", "mixed"):
                invoke(f"{name}_benchmark", "benchmark", name)
            invoke(f"{name}_diagnostic", "diagnostic", name)
        stage = "cost_table_and_gate"
        status("running", completed_processes=len(records))
        from .profile_report import generate
        result = generate(output)
        status("passed", completed_processes=len(records))
        return result
    except Exception as error:
        status("failed", error_type=type(error).__name__, message=str(error), completed_processes=len(records))
        raise
