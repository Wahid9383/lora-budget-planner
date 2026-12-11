"""Separate diagnostic endurance phase using the unchanged training update."""

import argparse
import math
from pathlib import Path

from .config import configure_cache, load_config, run_description
from .io import read_json, utc_now, write_json


def assess_growth(points, warmup=10):
    steady = [row for row in points if row["update"] >= warmup]
    if len(steady) != 200:
        raise ValueError("The declared endurance protocol requires 200 post-warmup updates")
    start = points[warmup-1]
    return {"allocated_growth_bytes": max(row["allocated_bytes"] for row in steady)-start["allocated_bytes"],
        "reserved_growth_bytes": max(row["reserved_bytes"] for row in steady)-start["reserved_bytes"],
        "pinned_owned_growth_bytes": max(row["pinned_owned_bytes"] for row in steady)-start["pinned_owned_bytes"],
        "handles_and_events_drained": all(row["live_handles"] == row["active_pinned_bytes"] == row["pending_events"] == 0 for row in steady),
        "pool_within_limit": all(row["pinned_owned_bytes"] <= row["pinned_limit_bytes"] for row in points)}


def run(cfg, plan_path, output):
    import torch
    from .costs import workload_key
    from .data import load_blocks
    from .environment import hardware_snapshot, probe_torch
    from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
    from .model import load_model, make_optimizer, parameter_digest, seed_everything
    from .policies import PolicyRuntime, resolve_plan
    from .train import update

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    plan = resolve_plan(cfg, plan_path=plan_path)
    write_json(output / "run_manifest.json", run_description(cfg, "endurance", created_at=utc_now(),
        plan=plan.to_dict(), warmup_updates=10, endurance_updates=200,
        primary_runtime_evidence=False, synchronized_diagnostics=True,
        copy_log_policy="Clear bounded example log after each update; cumulative counters retained",
        allocated_growth_limit_bytes=16*2**20, reserved_growth_limit_bytes=128*2**20,
        pinned_owned_growth_limit_bytes=0))
    sampler = runtime = None
    try:
        budget = enforce_budget(cfg)
        seed_everything(cfg["seed"])
        key = workload_key(cfg, budget, hardware_snapshot(), probe_torch())
        write_json(output / "workload_key.json", {"sha256": key.digest, **key.to_dict()})
        sampler = ProcessSampler(budget["device_uuid"]).start()
        from .shape_protocol import packed_data_path
        inputs, labels, _ = load_blocks(packed_data_path(cfg), cfg)
        model, _ = load_model(cfg)
        frozen = parameter_digest(model)
        model.to("cuda").train()
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        if any(action != "KEEP" for action in plan.actions):
            runtime = PolicyRuntime(model, optimizer, plan, cfg)
        points, cursor = [], 0
        for index in range(210):
            batches = []
            for _ in range(cfg["train"]["accumulation"]):
                ids = [(cursor+i) % len(inputs) for i in range(cfg["train"]["microbatch"])]
                batches.append((torch.from_numpy(inputs[ids].copy()), torch.from_numpy(labels[ids].copy())))
                cursor += len(ids)
            row = update(model, optimizer, scaler, batches, cfg, runtime=runtime, collect_metrics=False, audit=False)
            torch.cuda.synchronize()
            loss = float(row.pop("nll_sum_device").cpu())/row["target_tokens"]
            norm = float(row.pop("grad_norm_device").cpu())
            del row
            state = runtime.summary() if runtime else None
            pool = state["saved_tensors"]["pinned_pool"] if state else {}
            point = {"update": index, "loss": loss, "gradient_norm": norm if math.isfinite(norm) else None,
                **allocator_metrics(), "live_handles": state["saved_tensors"]["live_handles"] if state else 0,
                "pinned_owned_bytes": pool.get("owned_bytes", 0), "active_pinned_bytes": pool.get("active_bytes", 0),
                "pinned_limit_bytes": cfg["train"]["pinned_pool_limit_bytes"],
                "pending_events": state["pending_replay_events"] if state else 0}
            points.append(point)
            if runtime:
                runtime.manager.transfer_events.clear()
            if index % 20 == 9:
                write_json(output / "progress.json", {"completed_updates": index+1, "last_point": point})
        growth = assess_growth(points)
        memory = allocator_metrics()
        sampler.close()
        sampling = sampler.summary()
        envelope = validate_envelope(cfg, memory, sampling)
        steps = {int(value["step"].item()) for value in optimizer.state.values() if "step" in value}
        checks = {"all_210_updates_succeeded": steps == {210}, "frozen_weights_unchanged": parameter_digest(model) == frozen,
            "finite_losses_and_gradients": all(math.isfinite(row["loss"]) and row["gradient_norm"] is not None for row in points),
            "allocated_growth_bounded": growth["allocated_growth_bytes"] <= 16*2**20,
            "reserved_growth_bounded": growth["reserved_growth_bytes"] <= 128*2**20,
            "pinned_pool_no_post_warmup_growth": growth["pinned_owned_growth_bytes"] <= 0,
            "handles_and_events_drained": growth["handles_and_events_drained"],
            "pool_bounded": growth["pool_within_limit"], "envelope": envelope["passed"]}
        result = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
            "adapters_after_sha256": parameter_digest(model, True), "growth": growth, "points": points,
            "memory": memory, "sampling": sampling, "envelope": envelope, "primary_timing_claim": False,
            "runtime": runtime.summary() if runtime else None, "completed_at": utc_now()}
        if runtime:
            runtime.close()
        write_json(output / "summary.json", result)
        if result["status"] != "passed":
            raise RuntimeError(f"Endurance failed: {checks}")
    except Exception as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
            "error_type": type(error).__name__, "message": str(error), "at": utc_now()})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
        if runtime and not runtime.closed:
            runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, resolved=True)
    configure_cache(cfg)
    run(cfg, args.plan, args.output)
