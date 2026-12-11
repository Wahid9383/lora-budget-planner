#!/usr/bin/env python3
"""Run the primary study for one sequence length on one GPU.

Stages: correctness of every action against KEEP, the profile matrix, model fit
and holdout check, planning and capped validation, then tuning and five fresh
timed processes per selected policy. Results are in benchmark/benchmark_gate.json.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
from lora_budget.config import configure_cache, load_config  # noqa: E402
from lora_budget.io import file_sha256, read_json, utc_now, write_json  # noqa: E402
from lora_budget.pipeline import cpu_fit_environment, set_runtime_environment  # noqa: E402

CASES = {"keep": "keep", "keep_repeat": "keep", "checkpoint": "checkpoint", "offload": "offload",
         "alternating": "alternating", "mixed": "mixed"}
BUDGETS = ("tight", "middle", "loose")


def call(log, *argv, environment=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{utc_now()}] {log.stem}", flush=True)
    with log.open("w") as stream:
        subprocess.run([sys.executable, *map(str, argv)], stdout=stream, stderr=subprocess.STDOUT,
                       check=True, env=environment)


def vector_error(reference, candidate, limits):
    delta = (reference.double() - candidate.double()).norm().item()
    a, b = reference.double().norm().item(), candidate.double().norm().item()
    if a <= limits["near_zero_gradient_norm"]:
        return {"absolute_l2": delta, "passed": delta <= limits["near_zero_gradient_absolute"]}
    cosine = (reference.double() @ candidate.double()).item() / (a * b) if b else 0.0
    return {"relative_l2": delta / a, "cosine": cosine,
            "passed": delta / a <= limits["mixed_gradient_relative_l2"] and cosine >= limits["mixed_gradient_cosine_min"]}


def compare(root):
    """Losses, unscaled gradients and adapters of three updates against KEEP."""
    import torch
    from lora_budget.policy_validation import TOLERANCES as limits

    reference, rows = read_json(root / "keep/summary.json"), {}
    for name in list(CASES)[1:]:
        candidate, updates = read_json(root / name / "summary.json"), []
        for i, (left, right) in enumerate(zip(reference["updates"], candidate["updates"]), 1):
            a, b = [torch.load(root / case / f"update_{i:04d}.pt", map_location="cpu", weights_only=True)
                    for case in ("keep", name)]
            gradients = vector_error(a["gradients"], b["gradients"], limits)
            updates.append({"gradients": gradients, "adapters_bitwise_equal": torch.equal(a["adapters"], b["adapters"]),
                "passed": gradients["passed"] and left["block_ids"] == right["block_ids"]
                    and left["target_tokens"] == right["target_tokens"]
                    and math.isclose(left["loss"], right["loss"], rel_tol=limits["mixed_loss_rtol"],
                                     abs_tol=limits["mixed_loss_atol"])
                    and torch.allclose(a["adapters"], b["adapters"], rtol=limits["mixed_adapter_rtol"],
                                       atol=limits["mixed_adapter_atol"])})
        same = all(candidate[k] == reference[k] for k in ("frozen_sha256", "initial_adapters_sha256", "data_fingerprint"))
        rows[name] = {"updates": updates, "passed": candidate["status"] == "passed" and same
                      and len(updates) == 3 and all(row["passed"] for row in updates)}
    return rows


def correctness(cfg, config, root):
    from lora_budget.policies import RUNTIME_SOURCES

    call(root / "fixtures.out", "-c", "import sys; from lora_budget.config import load_config; "
         "from lora_budget.policy_validation import gpu_policy_fixtures; "
         "gpu_policy_fixtures(load_config(sys.argv[1], resolved=True), sys.argv[2])", config, root / "fixtures")
    for name, policy in CASES.items():
        call(root / f"{name}.out", "-m", "lora_budget.cli", "validate-policy", "--config", config,
             "--policy", policy, "--updates", 3, "--output", root / name)
    rows = compare(root)
    passed = read_json(root / "fixtures/summary.json")["status"] == "passed" and all(r["passed"] for r in rows.values())
    write_json(root / "comparison.json", rows)
    if not passed:
        raise RuntimeError(f"A policy does not reproduce KEEP; see {root / 'comparison.json'}")
    write_json(Path(os.environ["LORA_BUDGET_CAPABILITIES"]), {
        "correctness_gate": "passed", "checked_at": utc_now(), "model": cfg["model"],
        "tested_sequence_lengths": [cfg["data"]["sequence_length"]],
        "tested_layout": {k: cfg["train"][k] for k in ("microbatch", "accumulation")},
        "enabled_actions": ["KEEP", "CHECKPOINT", "OFFLOAD"], "evidence_root": str(root),
        "runtime_source_sha256": {n: file_sha256(ROOT / "src/lora_budget" / n) for n in RUNTIME_SOURCES}})


def fit(config, budgets, root):
    """CPU stage: fit, check the reserved policies, then search at the fixed budgets."""
    from lora_budget.planning import create_plan
    from lora_budget.profiled_simulator import fit as fit_model, validate_holdouts

    cfg = load_config(config, resolved=True)
    model = fit_model(root / "profiles", root / "planning/fit")
    result = validate_holdouts(root / "planning/fit/model.json", root / "planning/holdouts")
    if result["status"] != "passed":
        raise RuntimeError(f"Holdout predictions failed: {result['checks']}")
    write_json(root / "planning/budgets.json", {"profile_fingerprint": model["profile_fingerprint"],
        "budgets": {name: {"budget_total_bytes": budgets[name]} for name in BUDGETS}})
    for name in BUDGETS:
        create_plan(cfg, root / "planning/fit/model.json", root / "planning/holdouts/validation.json",
                    root / "planning/budgets.json", name, root / f"planning/plans/{name}.json")


def validate(config, root):
    for name in BUDGETS:
        call(root / f"logs/validate_{name}.out", "-m", "lora_budget.cli", "validate-plan", "--config", config,
             "--plan", root / f"planning/plans/{name}.json", "--output", root / f"validation/{name}")
    results = [read_json(root / f"validation/{name}/validation.json") for name in BUDGETS]
    rows = [row for result in results for row in result["rows"]]
    valid = [row for row in rows if row["status"] == "passed"]
    unseen = {tuple(r["runtime_policy"]["actions"]): r["time_relative_error"] for r in valid if r["unseen_policy_prediction"]}
    model_path = root / "planning/fit/model.json"
    model = read_json(model_path)
    checks = {"feasible_plan_at_every_budget": all(result["status"] == "passed" for result in results),
              "all_candidates_passed": len(valid) == len(rows),
              "three_unseen_policies": len(unseen) >= 3,
              "median_time_error_at_most_15_percent": bool(unseen) and statistics.median(unseen.values()) <= .15,
              "memory_within_margin": all(r["positive_memory_underprediction_bytes"] <= model["memory_margin_bytes"] for r in valid),
              "pinned_memory_exact": all(r["prediction"]["predicted_pinned_bytes"] == r["measured_pinned_bytes"] for r in valid)}
    write_json(root / "plan_gate.json", {"plan_gate": "passed" if all(checks.values()) else "failed", "checks": checks,
        "median_time_relative_error": statistics.median(unseen.values()) if unseen else None,
        "profile_fingerprint": model["profile_fingerprint"], "model_sha256": file_sha256(model_path)})
    if not all(checks.values()):
        raise RuntimeError(f"Plan validation failed: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--length", type=int, choices=(512, 1024, 2048), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", choices=("correctness", "profile", "plan", "benchmark"), default="benchmark")
    parser.add_argument("--fit-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, config = args.output.resolve(), ROOT / f"configs/seq{args.length}.yaml"
    budgets = read_json(ROOT / "configs/primary_budgets.json")[str(args.length)]
    cfg = load_config(config, resolved=True)
    configure_cache(cfg)
    if args.fit_only:
        return fit(config, budgets, root)
    from lora_budget.workload_protocol import workload_limits

    root.mkdir(parents=True)
    set_runtime_environment()
    deadline = time.monotonic() + workload_limits(cfg).allocation_seconds
    os.environ.update(LORA_BUDGET_CAPABILITIES=str(root / "capabilities.json"), LORA_BUDGET_DEADLINE=str(deadline))
    correctness(cfg, config, root / "correctness")
    if args.until == "correctness":
        return
    call(root / "logs/profile.out", "-m", "lora_budget.cli", "profile", "--stage", "matrix", "--config", config,
         "--shape", f"seq{args.length}_mb1", "--output", root / "profiles")
    if args.until == "profile":
        return
    call(root / "logs/fit.out", Path(__file__).resolve(), "--length", args.length, "--output", root, "--fit-only",
         environment=cpu_fit_environment(os.environ))
    validate(config, root)
    if args.until == "plan":
        return
    from lora_budget.benchmark import run
    result = run(root / "planning/fit/model.json", root / "plan_gate.json", root / "planning/budgets.json",
                 root / "benchmark", deadline)
    print(json.dumps(result["comparisons"], indent=2))
    if result["benchmark_gate"] != "passed":
        raise SystemExit(f"Benchmark checks failed: {result['checks']}")


if __name__ == "__main__":
    main()
