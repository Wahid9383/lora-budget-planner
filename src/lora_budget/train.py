"""One explicit, token-normalized update loop, shared by all enabled policies."""

import contextlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import ROOT, run_description
from .data import load_blocks
from .io import fingerprint, git_identity, utc_now, write_json
from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
from .model import audit_model, load_model, make_optimizer, parameter_digest, seed_everything


def token_nll(logits, labels):
    # Logits and loss temporaries intentionally stay inside the measured workload.
    shifted = logits[:, :-1, :].float().contiguous()
    targets = labels[:, 1:].contiguous()
    return F.cross_entropy(shifted.view(-1, shifted.shape[-1]), targets.view(-1),
                           ignore_index=-100, reduction="sum")


def update(model, optimizer, scaler, microbatches, cfg, device="cuda", observer=None,
           collect_metrics=True, audit=True, runtime=None, gradient_callback=None):
    """Divide every microstep's summed NLL by the same update-wide token count."""
    if runtime is not None:
        with runtime.capture(observer):
            return update(model, optimizer, scaler, microbatches, cfg, device=device, observer=observer,
                          collect_metrics=collect_metrics, audit=audit, gradient_callback=gradient_callback)
    count = sum(int((labels[:, 1:] != -100).sum()) for _, labels in microbatches)
    if count <= 0:
        raise ValueError("An optimizer update has no supervised target tokens")
    scope = observer.scope if observer is not None else lambda name: contextlib.nullcontext()
    point = observer.point if observer is not None else lambda name: None
    optimizer.zero_grad(set_to_none=True)
    summed_nll = torch.zeros((), device=device, dtype=torch.float32)
    precision = cfg["model"]["precision"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    for microstep, (ids, labels) in enumerate(microbatches):
        if observer is not None:
            observer.microstep = microstep
        with scope("input_h2d"):
            if observer is not None:
                observer.input_transfer(ids, "input_ids", device)
                observer.input_transfer(labels, "labels", device)
            ids, labels = ids.to(device), labels.to(device)
        autocast = torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" and precision != "fp32" else contextlib.nullcontext()
        with autocast:
            with scope("forward"):
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            point("after_forward")
            with scope("loss"):
                nll = token_nll(logits, labels)
            point("after_loss")
        with scope("backward"):
            point("before_backward")
            scaler.scale(nll / count).backward()
        point("after_backward")
        summed_nll.add_(nll.detach())
        del logits, nll
    scaler.unscale_(optimizer)
    if gradient_callback is not None:
        gradient_callback(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["train"]["gradient_clip"])
    gradient_finite = bool(torch.isfinite(grad_norm)) if collect_metrics else None
    frozen_have_gradients = False
    nonzero_a = nonzero_b = 0
    if audit:
        frozen_have_gradients = any(p.grad is not None for p in model.parameters() if not p.requires_grad)
        if frozen_have_gradients:
            raise RuntimeError("Frozen parameter acquired a gradient")
        nonzero_a = sum(p.grad is not None and bool(torch.count_nonzero(p.grad))
                        for name, p in model.named_parameters() if p.requires_grad and "lora_A" in name)
        nonzero_b = sum(p.grad is not None and bool(torch.count_nonzero(p.grad))
                        for name, p in model.named_parameters() if p.requires_grad and "lora_B" in name)
    scale_before = scaler.get_scale() if collect_metrics else None
    with scope("optimizer"):
        scaler.step(optimizer)
        scaler.update()
    point("after_optimizer")
    scale_after = scaler.get_scale() if collect_metrics else None
    with scope("zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    point("after_zero_grad")
    if not collect_metrics:
        # Detached, bounded GPU scalar records are read only after the timed block.
        return {"nll_sum_device": summed_nll.detach(), "grad_norm_device": grad_norm.detach(),
                "target_tokens": count, "forward_tokens": sum(ids.numel() for ids, _ in microbatches)}
    skipped = scale_after < scale_before
    loss = float(summed_nll.detach().cpu()) / count
    norm = float(grad_norm.detach().cpu()) if gradient_finite else None
    if not math.isfinite(loss) or (not gradient_finite and not skipped):
        raise RuntimeError("Nonfinite loss or unhandled nonfinite gradients")
    return {"loss": loss, "target_tokens": count, "forward_tokens": sum(ids.numel() for ids, _ in microbatches),
            "gradient_norm_before_clipping": norm, "gradient_finite": gradient_finite,
            "nonzero_lora_A_gradients": int(nonzero_a), "nonzero_lora_B_gradients": int(nonzero_b),
            "optimizer_step_skipped": skipped, "scaler_before": scale_before, "scaler_after": scale_after,
            "frozen_have_gradients": frozen_have_gradients}


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, model, optimizer, scaler, cfg, state, data_manifest, frozen_digest):
    payload = {"schema_version": 1, "config_fingerprint": fingerprint(cfg),
               "data_blocks_sha256": data_manifest["blocks_sha256"], "state": state,
               "frozen_digest": frozen_digest,
               "adapters": {name: cpu_tree(p) for name, p in model.named_parameters() if p.requires_grad},
               "optimizer": cpu_tree(optimizer.state_dict()), "scaler": scaler.state_dict(),
               "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                       "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}}
    path = Path(path)
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, scaler, cfg, data_manifest, frozen_digest):
    # Only load checkpoints generated by this trusted local training harness.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["config_fingerprint"] != fingerprint(cfg):
        raise ValueError("Checkpoint workload configuration differs")
    if payload["data_blocks_sha256"] != data_manifest["blocks_sha256"] or payload["frozen_digest"] != frozen_digest:
        raise ValueError("Checkpoint model or packed data identity differs")
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(payload["adapters"]):
        raise ValueError("Checkpoint adapter names differ")
    with torch.no_grad():
        for name, p in parameters.items():
            p.copy_(payload["adapters"][name])
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return payload["state"]


def train(cfg, data_dir, output, max_updates, resume=None, checkpoint_every=10, policy="keep", plan_path=None):
    if max_updates <= 0 or checkpoint_every <= 0:
        raise ValueError("Update and checkpoint counts must be positive")
    output = Path(output)
    from .policies import PolicyRuntime, resolve_plan
    plan = resolve_plan(cfg, policy, plan_path)
    if (output / "run_manifest.json").exists():
        raise FileExistsError(f"Run already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = run_description(cfg, "train", policy=plan.to_dict(), max_updates=max_updates,
                               created_at=utc_now(), resume=str(resume) if resume else None,
                               measurement_regime="diagnostic_smoke_not_final_benchmark",
                               optimizer={"name": "AdamW", "foreach": False, "fused": False,
                                          "capturable": False}, git=git_identity(ROOT))
    write_json(output / "run_manifest.json", manifest)  # Written before CUDA/model loading.
    write_json(output / "plan.json", plan.to_dict())
    sampler = runtime = None
    try:
        inputs, labels, data_manifest = load_blocks(data_dir, cfg)
        budget = enforce_budget(cfg)
        write_json(output / "budget.json", budget)
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(cfg["seed"])
        phase = [{"phase": "before_model_load", **allocator_metrics()}]
        model, target_modules = load_model(cfg)
        frozen_before = parameter_digest(model)
        model.to("cuda")
        model.train()
        phase.append({"phase": "after_model_placement_and_adapters", **allocator_metrics()})
        write_json(output / "model_audit.json", audit_model(model, target_modules))
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        if any(action != "KEEP" for action in plan.actions):
            runtime = PolicyRuntime(model, optimizer, plan, cfg)
        state = {"successful_updates": 0, "attempted_updates": 0, "next_block": 0,
                 "forward_tokens": 0, "supervised_target_tokens": 0, "skipped_updates": 0}
        if resume:
            state = restore_checkpoint(resume, model, optimizer, scaler, cfg, data_manifest, frozen_before)
        else:
            save_checkpoint(output / "initial.pt", model, optimizer, scaler, cfg, state.copy(), data_manifest, frozen_before)
        adapters_before = parameter_digest(model, trainable=True)
        metrics = []
        update_time = 0.0
        with (output / "metrics.jsonl").open("x") as stream:
            while state["successful_updates"] < max_updates:
                if state["attempted_updates"] > max_updates + 50:
                    raise RuntimeError("Too many GradScaler-skipped updates")
                batches, block_ids = [], []
                for _ in range(cfg["train"]["accumulation"]):
                    index = [(state["next_block"] + i) % len(inputs) for i in range(cfg["train"]["microbatch"])]
                    batches.append((torch.from_numpy(inputs[index].copy()), torch.from_numpy(labels[index].copy())))
                    block_ids.extend(index)
                    state["next_block"] += len(index)
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = update(model, optimizer, scaler, batches, cfg, runtime=runtime)
                torch.cuda.synchronize()
                duration = time.perf_counter() - started
                update_time += duration
                state["attempted_updates"] += 1
                state["successful_updates"] += int(not result["optimizer_step_skipped"])
                state["skipped_updates"] += int(result["optimizer_step_skipped"])
                state["forward_tokens"] += result["forward_tokens"]
                state["supervised_target_tokens"] += result["target_tokens"]
                result.update(state.copy(), duration_seconds=duration, block_ids=block_ids,
                              memory=allocator_metrics())
                metrics.append(result)
                import json
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                print(f"update={state['successful_updates']}/{max_updates} loss={result['loss']:.5f} "
                      f"seconds={duration:.3f} skipped={result['optimizer_step_skipped']}", flush=True)
                if len(metrics) == 1:
                    phase.append({"phase": "after_first_attempted_update", **allocator_metrics()})
                if (not result["optimizer_step_skipped"] and state["successful_updates"] % checkpoint_every == 0
                        and state["successful_updates"] < max_updates):
                    save_checkpoint(output / f"checkpoint_{state['successful_updates']:04d}.pt", model, optimizer,
                                    scaler, cfg, state.copy(), data_manifest, frozen_before)
        frozen_after = parameter_digest(model)
        adapters_after = parameter_digest(model, trainable=True)
        save_checkpoint(output / "final.pt", model, optimizer, scaler, cfg, state.copy(), data_manifest, frozen_before)
        phase.append({"phase": "final", **allocator_metrics()})
        sampler.close()
        sampling = sampler.summary()
        policy_metrics = runtime.summary() if runtime else {"plan": plan.to_dict(), "replay_count": 0}
        if runtime:
            sampling["owned_pinned_pool_bytes"] = runtime.manager.pool.owned_bytes
            sampling["peak_owned_pinned_pool_bytes"] = runtime.manager.pool.peak_owned_bytes
        memory = allocator_metrics()
        envelope = validate_envelope(cfg, memory, sampling)
        checks = {"frozen_unchanged": frozen_before == frozen_after,
                  "adapters_changed": adapters_before != adapters_after,
                  "finite_losses": all(math.isfinite(r["loss"]) for r in metrics),
                  "no_frozen_gradients": all(not r["frozen_have_gradients"] for r in metrics),
                  "later_A_and_B_gradients": any(r["nonzero_lora_A_gradients"] and r["nonzero_lora_B_gradients"]
                                                 for r in metrics if not r["optimizer_step_skipped"]),
                  "memory_envelope": envelope["passed"]}
        summary = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
                   "state": state, "frozen_before_sha256": frozen_before, "frozen_after_sha256": frozen_after,
                   "adapters_before_sha256": adapters_before, "adapters_after_sha256": adapters_after,
                   "memory": memory, "sampling": sampling, "envelope": envelope, "policy": policy_metrics,
                   "measured_update_seconds_sum": update_time,
                   "mean_attempt_seconds": update_time / len(metrics) if metrics else None,
                   "timing_is_diagnostic_includes_gradient_audits_and_synchronization": True,
                   "optimizer_state_dtypes": sorted({str(v.dtype) for values in optimizer.state.values()
                                                      for v in values.values() if isinstance(v, torch.Tensor)}),
                   "completed_at": utc_now()}
        write_json(output / "phase_memory.json", phase)
        write_json(output / "samples.json", sampler.records)
        write_json(output / "summary.json", summary)
        if runtime:
            runtime.close()
        if summary["status"] != "passed":
            raise RuntimeError(f"Baseline checks failed: {checks}")
        return summary
    except Exception as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
                                             "error_type": type(error).__name__, "message": str(error),
                                             "created_at": utc_now()})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
        if runtime and not runtime.closed:
            runtime.close()


def compare_checkpoints(left, right, output):
    a, b = [torch.load(path, map_location="cpu", weights_only=False) for path in (left, right)]
    def equal(x, y):
        if isinstance(x, torch.Tensor):
            return isinstance(y, torch.Tensor) and torch.equal(x, y)
        if isinstance(x, np.ndarray):
            return isinstance(y, np.ndarray) and np.array_equal(x, y)
        if isinstance(x, dict):
            return isinstance(y, dict) and x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return type(x) is type(y) and len(x) == len(y) and all(equal(u, v) for u, v in zip(x, y))
        return x == y
    checks = {key: equal(a[key], b[key]) for key in
              ("config_fingerprint", "data_blocks_sha256", "state", "frozen_digest", "adapters", "optimizer", "scaler", "rng")}
    result = {"status": "passed" if all(checks.values()) else "failed", "bitwise_equal": checks,
              "left": str(left), "right": str(right), "created_at": utc_now()}
    write_json(output, result)
    if result["status"] != "passed":
        raise RuntimeError(f"Restart comparison failed: {checks}")
    return result
