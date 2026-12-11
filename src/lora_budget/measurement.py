"""Fresh-process inventory/timing runs using the same training update function."""

import contextlib
import math
import statistics
import time
from pathlib import Path

import torch

from .config import ROOT, run_description
from .data import load_blocks
from .environment import hardware_snapshot, probe_torch
from .inventory import InventoryRecorder
from .io import git_identity, utc_now, write_json
from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
from .model import audit_model, load_model, make_optimizer, parameter_digest, seed_everything
from .policies import PolicyRuntime, resolve_plan
from .train import save_checkpoint, update


def successful_updates(optimizer):
    values = [int(state["step"].item()) for state in optimizer.state.values() if "step" in state]
    if not values or len(set(values)) != 1:
        raise RuntimeError("Cannot establish consistent optimizer update counts")
    return values[0]


def inventory_run(cfg, output, data_dir, mode="diagnostic", warmup=5, measured=5,
                  max_history=500000, save_state=False, retain_traces=True, policy="keep", plan_path=None):
    import json

    if warmup < 1 or measured < 1:
        raise ValueError("At least one warmup and one measured update are required")
    if mode not in ("diagnostic", "benchmark", "trace", "regions"):
        raise ValueError("Unsupported measurement mode")
    output = Path(output)
    plan = resolve_plan(cfg, policy, plan_path)
    if (output / "run_manifest.json").exists():
        raise FileExistsError(f"Run already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_manifest.json", run_description(cfg, "inventory", policy=plan.to_dict(), mode=mode,
        warmup_updates=warmup, measured_updates=measured, created_at=utc_now(), git=git_identity(ROOT),
        primary_measurement="wall_time_for_complete_update_block",
        scalar_extraction="after_timed_block", per_parameter_gradient_audits_in_timing=False,
        diagnostic_profiler="separate_trace_mode_only", max_allocator_history_entries=max_history,
        full_traces_retained=retain_traces,
        final_performance_evidence=False))
    write_json(output / "plan.json", plan.to_dict())
    recorder = sampler = profiler = runtime = timer = None
    try:
        inputs, labels, data_manifest = load_blocks(data_dir, cfg)
        budget = enforce_budget(cfg)
        write_json(output / "budget.json", budget)
        hardware, api = hardware_snapshot(), probe_torch()
        write_json(output / "environment.json", hardware)
        write_json(output / "api_capabilities.json", api)
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(cfg["seed"])
        from .costs import workload_key
        key = workload_key(cfg, budget, hardware, api)
        write_json(output / "workload_key.json", {"sha256": key.digest, **key.to_dict()})
        if mode in ("diagnostic", "trace"):
            recorder = InventoryRecorder(output, history=mode == "diagnostic", max_events=max_history,
                                         retain_traces=retain_traces)
            recorder.begin_window("startup")
            recorder.point("before_model_load")
        with recorder.scope("model_load") if recorder else contextlib.nullcontext():
            model, targets = load_model(cfg, observer=recorder)
        frozen_before = parameter_digest(model)
        with recorder.scope("gpu_placement") if recorder else contextlib.nullcontext():
            model.to("cuda")
        model.train()
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        if any(action != "KEEP" for action in plan.actions) or mode == "regions":
            runtime = PolicyRuntime(model, optimizer, plan, cfg)
        if mode == "regions":
            from .region_costs import RegionTimer
            timer = RegionTimer(runtime)
        if recorder:
            recorder.attach(model, optimizer)
            recorder.point("after_gpu_placement")
        write_json(output / "model_audit.json", audit_model(model, targets))
        next_block = 0
        records = []
        def one_update(index, observed):
            nonlocal next_block
            batches, block_ids = [], []
            for _ in range(cfg["train"]["accumulation"]):
                ids = [(next_block + i) % len(inputs) for i in range(cfg["train"]["microbatch"])]
                batches.append((torch.from_numpy(inputs[ids].copy()), torch.from_numpy(labels[ids].copy())))
                block_ids.extend(ids)
                next_block += len(ids)
            if observed:
                observed.update_index = index
            if timer:
                timer.start_update(index, index < warmup)
            with observed.observe() if observed and runtime is None else contextlib.nullcontext():
                record = update(model, optimizer, scaler, batches, cfg, observer=observed,
                                collect_metrics=False, audit=False, runtime=runtime)
            record.update(update=index, block_ids=block_ids, warmup=index < warmup)
            records.append(record)
        for index in range(warmup):
            one_update(index, recorder if index == 0 else None)
            if index == 0 and recorder:
                torch.cuda.synchronize()
                recorder.end_window()
        torch.cuda.synchronize()
        warmup_memory = allocator_metrics()
        # Counter boundaries are outside primary timing. They distinguish the
        # measured copy/replay work from warmup without adding per-update syncs.
        warmup_runtime = runtime.summary() if runtime else None
        count_before = successful_updates(optimizer)
        if recorder:
            recorder.begin_window("steady_state")
            recorder.point("before_timed_block")
        if mode == "trace":
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with profiler if profiler else contextlib.nullcontext():
            for index in range(warmup, warmup + measured):
                one_update(index, recorder)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        # All CUDA work, batch movement, optimizer work and zeroing are included.
        # Detailed tensor scans, host scalar reads, file writes and hashes follow.
        timed_memory = allocator_metrics()
        timed_runtime = runtime.summary() if runtime else None
        count_after = successful_updates(optimizer)
        if timer:
            timing_summary = timer.summary()
            write_json(output / "region_times.json", timer.samples)
            write_json(output / "region_timing_summary.json", timing_summary)
        if recorder:
            recorder.point("after_timed_block")
            recorder.end_window()
        if profiler:
            profiler.export_chrome_trace(str(output / "diagnostic_trace.json"))
        for record in records:
            record["loss"] = float(record.pop("nll_sum_device").cpu()) / record["target_tokens"]
            norm = float(record.pop("grad_norm_device").cpu())
            record["gradient_norm_before_clipping"] = norm if math.isfinite(norm) else None
        frozen_after = parameter_digest(model)
        adapter_digest = parameter_digest(model, trainable=True)
        state = {"successful_updates": count_after, "attempted_updates": warmup + measured,
                 "next_block": next_block, "forward_tokens": sum(r["forward_tokens"] for r in records),
                 "supervised_target_tokens": sum(r["target_tokens"] for r in records),
                 "skipped_updates": warmup + measured - count_after}
        if save_state:
            save_checkpoint(output / "final.pt", model, optimizer, scaler, cfg, state, data_manifest, frozen_before)
        if recorder:
            recorder.close()
            diagnostics = recorder.summary()
        else:
            diagnostics = {"hooks_enabled": False, "allocator_history_enabled": False,
                           "profiler_enabled": False, "activation_offload_transfers": {"H2D_bytes": 0, "D2H_bytes": 0},
                           "replay_seconds": 0, "replay_execution_count": 0}
        if runtime:
            policy_metrics = runtime.summary()
            write_json(output / "activation_transfer_events.json", runtime.manager.transfer_events)
            diagnostics.update(runtime_policy=policy_metrics,
                activation_offload_transfers=policy_metrics["saved_tensors"]["counts"],
                replay_seconds=policy_metrics["replay_seconds"],
                replay_execution_count=policy_metrics["replay_count"], replay_count_scope="all_executed_updates")
        sampler.close()
        sampling, memory = sampler.summary(), allocator_metrics()
        if runtime:
            sampling["owned_pinned_pool_bytes"] = runtime.manager.pool.owned_bytes
            sampling["peak_owned_pinned_pool_bytes"] = runtime.manager.pool.peak_owned_bytes
        envelope = validate_envelope(cfg, memory, sampling)
        checks = {"frozen_unchanged": frozen_before == frozen_after,
                  "all_updates_succeeded": count_after == warmup + measured,
                  "timed_updates_succeeded": count_after - count_before == measured,
                  "losses_finite": all(math.isfinite(r["loss"]) for r in records),
                  "gradients_finite": all(r["gradient_norm_before_clipping"] is not None for r in records),
                  "frozen_have_no_gradients": all(p.grad is None for p in model.parameters() if not p.requires_grad),
                  "memory_envelope": envelope["passed"]}
        if mode == "diagnostic":
            checks.update({"history_complete": all(not w["history_errors"] for w in diagnostics["windows"]),
                           "common_event_reconciliation": all(w["all_common_event_checks_pass"] for w in diagnostics["windows"]),
                           "saved_payloads_released": diagnostics["live_saved_handles_at_end"] == 0,
                           "hook_cleanup": not diagnostics["cleanup_errors"],
                           "requested_peak_reconciles": all(w["requested_peak"]["category_sum_equals_requested_peak"]
                                                            for w in diagnostics["windows"])})
        if runtime:
            offload_state = policy_metrics["saved_tensors"]
            checks.update(runtime_payloads_released=offload_state["live_handles"] == 0,
                          runtime_pool_idle=offload_state["pinned_pool"]["active_bytes"] == 0,
                          pinned_pool_bounded=offload_state["pinned_pool"]["peak_owned_bytes"] <= offload_state["pinned_pool"]["limit_bytes"],
                          runtime_cleanup=not offload_state["cleanup_errors"])
        if timer:
            checks.update(region_events_drained=timing_summary["pending_events"] == 0,
                          region_scopes_closed=timing_summary["open_module_scopes"] == 0)
        summary = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
                   "runtime_after_warmup": warmup_runtime, "runtime_after_timed_block": timed_runtime,
                   "mode": mode, "warmup_updates": warmup, "measured_updates": measured,
                   "timed_block_seconds": elapsed, "seconds_per_update": elapsed / measured,
                   "memory": memory, "memory_after_warmup": warmup_memory,
                   "memory_after_timed_block": timed_memory, "sampling": sampling, "envelope": envelope,
                   "state": state, "frozen_before_sha256": frozen_before, "frozen_after_sha256": frozen_after,
                   "adapters_after_sha256": adapter_digest, "diagnostics": diagnostics,
                   "input_block_sequence_fingerprint": __import__("hashlib").sha256(
                       json.dumps([r["block_ids"] for r in records]).encode()).hexdigest(),
                   "final_performance_evidence": False, "completed_at": utc_now()}
        write_json(output / "inventory.json", summary)
        with (output / "metrics.jsonl").open("w") as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(output / "samples.json", sampler.records)
        if runtime:
            runtime.close()
        if summary["status"] != "passed":
            raise RuntimeError(f"Inventory checks failed: {checks}")
        return {key: summary[key] for key in ("status", "mode", "checks", "seconds_per_update", "state")}
    except Exception as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
                   "error_type": type(error).__name__, "message": str(error), "created_at": utc_now()})
        raise
    finally:
        if recorder and not recorder.closed:
            recorder.close()
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
        if runtime and not runtime.closed:
            runtime.close()
