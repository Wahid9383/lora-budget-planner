"""CUDA behavioral checks and initial external-memory calibration."""

import copy
import gc
import inspect
import math
import os
import time
from pathlib import Path

import torch

from .config import run_description, write_config
from .environment import hardware_snapshot, probe_torch
from .io import utc_now, write_json
from .memory import GIB, MIB, ProcessSampler, allocator_metrics, canonical_gpu_uuid


def api_behavior_checks():
    from torch.utils import checkpoint as cp

    values = torch.linspace(-0.5, 0.5, 128, device="cuda")
    def gradient(mode):
        x = values.clone().requires_grad_(True)
        if mode == "checkpoint":
            out = cp.checkpoint(lambda z: z.sin() * z, x, use_reentrant=False)
        elif mode == "save_on_cpu":
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                out = x.sin() * x
        elif mode == "hooks":
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().cpu(), lambda t: t.cuda()):
                out = x.sin() * x
        else:
            out = x.sin() * x
        out.sum().backward()
        return x.grad.detach()
    reference = gradient("keep")
    checks = {}
    for mode in ("checkpoint", "save_on_cpu", "hooks"):
        checks[mode + "_gradient"] = torch.allclose(gradient(mode), reference, rtol=1e-5, atol=1e-7)
    # Stochastic replay must restore the same RNG as KEEP.
    dropout_gradients = []
    for checkpointed in (False, True):
        torch.manual_seed(77)
        x = values.clone().requires_grad_(True)
        fn = lambda z: torch.nn.functional.dropout(z, p=0.25, training=True).sin()
        out = cp.checkpoint(fn, x, use_reentrant=False, preserve_rng_state=True) if checkpointed else fn(x)
        out.sum().backward()
        dropout_gradients.append(x.grad.detach())
    checks["checkpoint_dropout_rng"] = torch.equal(*dropout_gradients)
    if hasattr(cp, "create_selective_checkpoint_contexts"):
        calls = {"save": 0}
        def policy(ctx, op, *args, **kwargs):
            return cp.CheckpointPolicy.MUST_SAVE if op == torch.ops.aten.sin.default else cp.CheckpointPolicy.PREFER_RECOMPUTE
        def pack(t):
            calls["save"] += 1
            return t.detach().cpu()
        x = values.clone().requires_grad_(True)
        kwargs = {}
        if "respect_saved_tensors_hooks" in inspect.signature(cp.checkpoint).parameters:
            kwargs["respect_saved_tensors_hooks"] = True
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t.cuda()):
            result = cp.checkpoint(lambda z: z.sin() * z, x, use_reentrant=False,
                                   context_fn=lambda: cp.create_selective_checkpoint_contexts(policy), **kwargs)
            result.sum().backward()
        checks["sac_gradient"] = torch.allclose(x.grad, reference, rtol=1e-5, atol=1e-7)
        checks["sac_outer_pack_calls"] = calls["save"]
        checks["sac_hook_composition_enabled_for_production"] = False
    return checks


def probe(cfg, output, budget_gib, resolved_config):
    output = Path(output)
    if (output / "run_manifest.json").exists():
        raise FileExistsError(f"Probe already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    total = int(budget_gib * GIB)
    write_json(output / "run_manifest.json", run_description(cfg, "probe", created_at=utc_now(),
                                                             probe_budget_total_bytes=total,
                                                             measurement_regime="feasibility_calibration"))
    sampler = None
    try:
        hardware = hardware_snapshot()
        write_json(output / "environment.json", hardware)
        caps = probe_torch()
        write_json(output / "api_capabilities.json", caps)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible GPU is required")
        torch.cuda.init()
        props = torch.cuda.get_device_properties(0)
        write_json(output / "device.json", {"uuid_raw": str(props.uuid), "name": props.name,
                                           "total_bytes": props.total_memory})
        if not 0 < total <= props.total_memory:
            raise ValueError("Requested probe budget exceeds visible VRAM")
        # cuInit may leave the primary context lazy. A real tiny allocation makes
        # this process visible to NVML before measuring context/library residuals.
        context_seed = torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        sampler = ProcessSampler(str(props.uuid)).start()
        initial = sampler.sample()
        for _ in range(10):
            if initial is not None and initial["process_device_bytes"] is not None:
                break
            time.sleep(0.1)
            initial = sampler.sample()
        if initial is None or initial["process_device_bytes"] is None:
            write_json(output / "nvml_initial_failure.json", {"sample": initial, "errors": sampler.errors})
            raise RuntimeError("NVML could not measure our process device memory")
        initial_external = max(0, initial["process_device_bytes"] - torch.cuda.memory_reserved())
        provisional_allowance = math.ceil((initial_external + 256 * MIB) / MIB) * MIB
        torch.cuda.memory.set_per_process_memory_fraction((total - provisional_allowance) / props.total_memory)
        torch.manual_seed(cfg["seed"])
        base = torch.nn.Linear(128, 128, bias=False, dtype=torch.float16, device="cuda").requires_grad_(False)
        adapter = torch.nn.Linear(128, 128, bias=False, dtype=torch.float32, device="cuda")
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-4, foreach=False, fused=False)
        scaler = torch.amp.GradScaler("cuda")
        data = torch.randn(8, 128, device="cuda")
        before = adapter.weight.detach().clone()
        losses = []
        successful = 0
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = (base(data) + adapter(data)).float().square().mean()
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            successful += int(scaler.get_scale() >= old_scale)
            losses.append(float(loss.detach().cpu()))
        checks = {"cuda_optimizer_update": successful > 0 and not torch.equal(before, adapter.weight),
                  "loss_finite": all(math.isfinite(x) for x in losses),
                  "frozen_no_gradients": base.weight.grad is None}
        checks.update(api_behavior_checks())
        transfers = []
        for size in (64 * 1024, 1024 * 1024, 4 * 1024 * 1024):
            host = torch.arange(size, dtype=torch.int64).remainder(251).to(torch.uint8).pin_memory()
            device = torch.empty(size, dtype=torch.uint8, device="cuda")
            copied = torch.empty_like(host, pin_memory=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            device.copy_(host, non_blocking=False)
            torch.cuda.synchronize()
            h2d = time.perf_counter() - start
            start = time.perf_counter()
            copied.copy_(device, non_blocking=False)
            torch.cuda.synchronize()
            d2h = time.perf_counter() - start
            correct = torch.equal(host, copied)
            checks[f"pinned_copy_{size}_bytes"] = correct
            transfers.append({"bytes": size, "h2d_seconds": h2d, "d2h_seconds": d2h,
                              "round_trip_equal": correct, "mode": "blocking", "pilot_only": True})
        torch.cuda.synchronize()
        residuals = []
        for _ in range(3):
            sample = sampler.sample()
            if sample is not None and sample["process_device_bytes"] is not None:
                residuals.append(max(0, sample["process_device_bytes"] - torch.cuda.memory_reserved()))
        if not residuals:
            raise RuntimeError("External memory allowance could not be measured")
        allowance = math.ceil((max([initial_external, *residuals]) + 256 * MIB) / MIB) * MIB
        # Behavioral allocator-cap test, separate from model training and timing.
        del base, adapter, optimizer, scaler, data, before, host, device, copied, loss, context_seed
        gc.collect()
        torch.cuda.empty_cache()
        old_cap = total - allowance
        torch.cuda.memory.set_per_process_memory_fraction(128 * MIB / props.total_memory)
        cap_failed_as_expected = False
        small = torch.empty(32 * MIB, dtype=torch.uint8, device="cuda")
        try:
            too_large = torch.empty(256 * MIB, dtype=torch.uint8, device="cuda")
            del too_large
        except torch.cuda.OutOfMemoryError:
            cap_failed_as_expected = True
        finally:
            del small
            torch.cuda.empty_cache()
            torch.cuda.memory.set_per_process_memory_fraction(old_cap / props.total_memory)
        checks["allocator_cap_rejects_oversized_allocation"] = cap_failed_as_expected
        sampler.close()
        sampling = sampler.summary()
        checks["assigned_gpu_uncontaminated"] = not sampling["other_compute_pids_on_assigned_gpu"]
        checks["sampler_working"] = not sampling["sampling_errors"]
        boolean_checks = {key: value for key, value in checks.items() if type(value) is bool and
                          key != "sac_hook_composition_enabled_for_production"}
        result = {"status": "passed" if all(boolean_checks.values()) else "failed", "checks": checks,
                  "device": {"name": props.name, "uuid": canonical_gpu_uuid(props.uuid), "total_bytes": props.total_memory,
                             "compute_capability": [props.major, props.minor],
                             "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False)},
                  "allocator_backend": torch.cuda.memory.get_allocator_backend(),
                  "external_allowance_bytes": allowance,
                  "external_allowance_method": "maximum sampled process-minus-reserved residual after context/library warmup, plus 256 MiB; revalidate in full training",
                  "initial_external_bytes": initial_external, "warmup_external_residuals_bytes": residuals,
                  "provisional_allowance_bytes": provisional_allowance, "sampling": sampling,
                  "memory": allocator_metrics(), "transfers": transfers, "losses": losses,
                  "enabled_production_actions": ["KEEP"], "completed_at": utc_now()}
        write_json(output / "probe_results.json", result)
        if result["status"] != "passed":
            raise RuntimeError(f"CUDA behavioral probe failed: {boolean_checks}")
        resolved = copy.deepcopy(cfg)
        resolved["train"]["budget_total_bytes"] = total
        resolved["train"]["external_allowance_bytes"] = allowance
        write_config(resolved_config, resolved)
        return result
    except Exception as error:
        write_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                                             "message": str(error), "created_at": utc_now()})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
