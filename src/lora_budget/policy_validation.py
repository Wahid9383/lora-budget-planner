"""Correctness runs on the real model and on small GPU fixtures."""

import gc
import json
import math
import time
import weakref
from pathlib import Path

import torch

from .config import ROOT, run_description
from .data import load_blocks, local_inputs
from .fixtures import tiny_model
from .io import fingerprint, git_identity, read_json, utc_now, write_json
from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
from .model import audit_model, load_model, make_optimizer, parameter_digest, seed_everything
from .policies import PolicyRuntime, uniform_plan
from .region_costs import RegionTimer
from .train import update


TOLERANCES = {"tiny_fp32_rtol": 1e-5, "tiny_fp32_atol": 1e-7,
              "mixed_gradient_relative_l2": 1e-2, "mixed_gradient_cosine_min": 0.999,
              "near_zero_gradient_norm": 1e-12, "near_zero_gradient_absolute": 1e-7,
              "mixed_loss_rtol": 1e-5, "mixed_loss_atol": 1e-6,
              "mixed_adapter_relative_l2": 1e-3, "mixed_adapter_rtol": 1e-4,
              "mixed_adapter_atol": 1e-6}


def trainable_vector(model, gradients=False):
    tensors = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        tensor = parameter.grad if gradients else parameter
        if tensor is None:
            raise RuntimeError(f"Missing trainable gradient: {name}")
        tensors.append(tensor.detach().float().cpu().flatten())
    return torch.cat(tensors)


def real_policy_case(cfg, output, policy, updates=3, plan_path=None, data_dir=None):
    from .shape_protocol import packed_data_path

    data_dir = Path(data_dir) if data_dir else packed_data_path(cfg)
    output = Path(output)
    if (output / "run_manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    model_path, _ = local_inputs(cfg)
    blocks = read_json(model_path / "config.json")["num_hidden_layers"]
    if plan_path:
        from .policies import Plan
        plan = Plan.from_dict(read_json(plan_path), blocks)
    else:
        plan = uniform_plan(policy, blocks)
    write_json(output / "run_manifest.json", run_description(cfg, "validate-policy", created_at=utc_now(),
        policy=plan.to_dict(), updates=updates, tolerances=TOLERANCES, data_directory=str(data_dir), git=git_identity(ROOT),
        measurement_regime="correctness_diagnostic_not_performance", final_performance_evidence=False))
    write_json(output / "plan.json", plan.to_dict())
    sampler = runtime = None
    try:
        inputs, labels, data_manifest = load_blocks(data_dir, cfg)
        budget = enforce_budget(cfg)
        write_json(output / "budget.json", budget)
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(cfg["seed"])
        model, targets = load_model(cfg)
        frozen_before = parameter_digest(model)
        model.to("cuda").train()
        initial_adapters = parameter_digest(model, True)
        write_json(output / "model_audit.json", audit_model(model, targets))
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        runtime = PolicyRuntime(model, optimizer, plan, cfg)
        timer = RegionTimer(runtime)
        rows, cursor = [], 0
        for step in range(updates):
            timer.start_update(step, warmup=False)
            batches, ids = [], []
            for _ in range(cfg["train"]["accumulation"]):
                indices = [(cursor + i) % len(inputs) for i in range(cfg["train"]["microbatch"])]
                batches.append((torch.from_numpy(inputs[indices].copy()), torch.from_numpy(labels[indices].copy())))
                ids.extend(indices)
                cursor += len(indices)
            gradients = []
            def capture(module):
                gradients.append(trainable_vector(module, gradients=True))
            began = time.perf_counter()
            row = update(model, optimizer, scaler, batches, cfg, runtime=runtime, gradient_callback=capture)
            torch.cuda.synchronize()
            row.update(update=step + 1, block_ids=ids, diagnostic_seconds=time.perf_counter() - began,
                       runtime=runtime.summary())
            torch.save({"gradients": gradients[0], "adapters": trainable_vector(model)},
                       output / f"update_{step+1:04d}.pt")
            rows.append(row)
            print(f"{plan.policy_id}: update {step+1}/{updates}, loss={row['loss']:.6f}", flush=True)
            if runtime.manager.live_handles:
                raise RuntimeError("Saved payloads survived a completed update")
        final_runtime = runtime.summary()
        write_json(output / "region_timing_summary.json", timer.summary())
        write_json(output / "region_times.json", timer.samples)
        write_json(output / "activation_transfer_events.json", runtime.manager.transfer_events)
        frozen_after = parameter_digest(model)
        final_adapters = parameter_digest(model, True)
        memory = allocator_metrics()
        sampler.close()
        sampling = sampler.summary()
        envelope = validate_envelope(cfg, memory, sampling)
        offload = final_runtime["saved_tensors"]
        d2h = [event for event in runtime.manager.transfer_events if event["direction"] == "D2H"]
        checks = {"frozen_unchanged": frozen_before == frozen_after,
                  "adapters_updated": initial_adapters != final_adapters,
                  "all_optimizer_updates_succeeded": not any(row["optimizer_step_skipped"] for row in rows),
                  "first_A_zero_expected": rows[0]["nonzero_lora_A_gradients"] == 0,
                  "later_A_and_B_gradients": any(row["nonzero_lora_A_gradients"] and row["nonzero_lora_B_gradients"] for row in rows[1:]),
                  "no_persistent_storage_copied": all(event["source_was_protected"] is False for event in d2h),
                  "pool_within_limit": offload["pinned_pool"]["peak_owned_bytes"] <= offload["pinned_pool"]["limit_bytes"],
                  "all_payloads_released": offload["live_handles"] == offload["live_offloaded_handles"] == 0,
                  "no_active_pinned_buffers": offload["pinned_pool"]["active_bytes"] == 0,
                  "no_cleanup_errors": not offload["cleanup_errors"], "memory_envelope": envelope["passed"]}
        if "OFFLOAD" in plan.actions:
            checks["offload_exercised"] = offload["selected"].get("offloaded", 0) > 0
            checks["reloads_exercised"] = offload["counts"].get("H2D_count", 0) > 0
        if "CHECKPOINT" in plan.actions:
            checks["checkpoint_replay_exercised"] = final_runtime["replay_count"] > 0 and final_runtime["replay_seconds"] > 0
        result = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
                  "policy": plan.to_dict(), "runtime": final_runtime, "updates": rows,
                  "memory": memory, "sampling": sampling, "envelope": envelope,
                  "frozen_sha256": frozen_after, "initial_adapters_sha256": initial_adapters,
                  "final_adapters_sha256": final_adapters, "data_fingerprint": data_manifest["blocks_sha256"],
                  "completed_at": utc_now(), "final_performance_evidence": False}
        runtime.close()
        write_json(output / "summary.json", result)
        if result["status"] != "passed":
            raise RuntimeError(f"Policy runtime checks failed: {checks}")
        return {"status": result["status"], "policy": plan.policy_id, "checks": checks}
    except Exception as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
            "error_type": type(error).__name__, "message": str(error), "at": utc_now()})
        raise
    finally:
        gc.collect()
        if runtime and not runtime.closed:
            runtime.close()
        if sampler and not sampler.stop_event.is_set():
            sampler.close()


def gpu_policy_fixtures(cfg, output):
    import copy

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_manifest.json", run_description(cfg, "gpu-policy-fixtures", created_at=utc_now(),
        fixture_shape={"batch": 2, "sequence_length": 8, "layers": 3, "precision": "FP32"},
        tolerances=TOLERANCES, final_performance_evidence=False, git=git_identity(ROOT)))
    budget = enforce_budget(cfg)
    results = []
    for dropout in (0.0, 0.25):
        for policy in ("checkpoint", "offload", "alternating", "mixed"):
            seed_everything(42)
            reference, tiny_cfg = tiny_model(cfg, dropout=dropout, layers=3)
            candidate = copy.deepcopy(reference)
            reference.to("cuda").train()
            candidate.to("cuda").train()
            left, right = make_optimizer(reference, tiny_cfg), make_optimizer(candidate, tiny_cfg)
            runtime = PolicyRuntime(candidate, right, uniform_plan(policy, 3, minimum_bytes=1), tiny_cfg)
            timer = RegionTimer(runtime)
            x = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 2], [1, 6, 8, 10, 12, 14, 16, 2]])
            y = x.clone()
            y[0, :3], y[1, :5] = -100, -100
            batches = [(x[:1], y[:1]), (x[1:], y[1:])]
            for step in range(3):
                timer.start_update(step, warmup=False)
                gradients = []
                def capture(module):
                    gradients.append(trainable_vector(module, gradients=True))
                seed_everything(77 + step)
                a = update(reference, left, torch.amp.GradScaler("cuda", enabled=False), batches, tiny_cfg,
                           gradient_callback=capture)
                seed_everything(77 + step)
                b = update(candidate, right, torch.amp.GradScaler("cuda", enabled=False), batches, tiny_cfg,
                           gradient_callback=capture, runtime=runtime)
                torch.testing.assert_close(torch.tensor(a["loss"]), torch.tensor(b["loss"]), rtol=1e-5, atol=1e-7)
                torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-5, atol=1e-7)
                torch.testing.assert_close(trainable_vector(reference), trainable_vector(candidate), rtol=1e-5, atol=1e-7)
            stats = runtime.summary()
            stats["region_timing"] = timer.summary()
            if "OFFLOAD" in runtime.plan.actions:
                assert stats["saved_tensors"]["selected"].get("offloaded", 0) > 0
            assert runtime.manager.live_handles == 0
            runtime.close()
            results.append({"policy": policy, "dropout": dropout, "status": "passed", "runtime": stats})
            write_json(output / "numerical_cases.json", results)
            del reference, candidate, left, right, runtime
            gc.collect()
    # One real offloaded payload: original GPU object is collectable; repeat reloads.
    seed_everything(42)
    model, tiny_cfg = tiny_model(cfg)
    model.to("cuda")
    optimizer = make_optimizer(model, tiny_cfg)
    runtime = PolicyRuntime(model, optimizer, uniform_plan("offload", 2, 1), tiny_cfg)
    tensor = torch.ones(65536, device="cuda")
    other_tensor = torch.full_like(tensor, 2)
    source_reference = weakref.ref(tensor)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=False, profile_memory=False, with_stack=False) as profiler:
        with runtime.manager.region("copy_fixture", "OFFLOAD"):
            handle = runtime.manager.pack(tensor)
            other_handle = runtime.manager.pack(other_tensor)
        assert handle.offloaded and handle.payload.device.type == "cpu" and handle.payload.is_pinned()
        del tensor, other_tensor
        gc.collect()
        assert source_reference() is None
        first = runtime.manager.unpack(handle)
        second = runtime.manager.unpack(other_handle)  # Packing order, not reverse order.
        repeated = runtime.manager.unpack(handle)
    torch.cuda.synchronize()
    assert torch.equal(first, repeated) and bool(torch.all(first == 1)) and bool(torch.all(second == 2))
    profiler.export_chrome_trace(str(output / "activation_copy_trace.json"))
    copies = [event for event in read_json(output / "activation_copy_trace.json")["traceEvents"]
              if event.get("cat") == "gpu_memcpy"]
    actual = {direction: [e for e in copies if token in e.get("name", "")]
              for direction, token in (("D2H", "DtoH"), ("H2D", "HtoD"))}
    expected = runtime.manager.summary()["counts"]
    copy_checks = {direction + "_count": len(events) == expected[direction + "_count"]
                   for direction, events in actual.items()}
    copy_checks.update({direction + "_bytes": sum(e["args"].get("Bytes", e["args"].get("bytes", 0)) for e in events) == expected[direction + "_bytes"]
                        for direction, events in actual.items()})
    del handle, other_handle, first, second, repeated
    gc.collect()
    assert runtime.manager.live_handles == 0 and runtime.manager.pool.active_bytes == 0
    copy_stats = runtime.summary()
    runtime.close()
    assert runtime.manager.pool.owned_bytes == 0
    assert all(copy_checks.values())
    result = {"status": "passed", "cases": results, "copy_checks": copy_checks,
              "copy_fixture": copy_stats, "source_tensor_collected_while_cpu_payload_alive": True,
              "budget": budget, "tolerances": TOLERANCES, "completed_at": utc_now()}
    write_json(output / "summary.json", result)
    print("All GPU FP32 policy/dropout/view/repeated-unpack fixtures passed", flush=True)
    return result
