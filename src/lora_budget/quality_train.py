"""Diagnostic trajectories and resumable one-epoch matched training.

Uses train.update without modifying the validated runtime or performance
collector. CPU gradient digests and scalar extraction are diagnostic work;
none of this module's durations are primary benchmark results.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .config import configure_cache, load_config, run_description
from .io import read_json, utc_now, write_json
from .quality_protocol import epoch_groups, token_target


def gradient_digest(model):
    import torch

    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise RuntimeError(f"Adapter has no gradient: {name}")
            digest.update(name.encode())
            digest.update(parameter.grad.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def run(cfg, plan_path, output, training_seed, stop_updates, resume=None, deadline=None):
    import torch
    from .costs import workload_key
    from .data import load_blocks
    from .environment import hardware_snapshot, probe_torch
    from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
    from .model import load_model, make_optimizer, parameter_digest, seed_everything
    from .policies import PolicyRuntime, resolve_plan
    from .train import restore_checkpoint, save_checkpoint, update

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    plan = resolve_plan(cfg, plan_path=plan_path)
    inputs, labels, data_manifest = load_blocks("artifacts/data/seq512", cfg)
    groups = epoch_groups(len(inputs), cfg["train"]["microbatch"], cfg["train"]["accumulation"])
    target = token_target(inputs, labels, groups)
    if not 0 < stop_updates <= target["updates"]:
        raise ValueError("Training endpoint must be within the frozen complete traversal")
    write_json(output / "run_manifest.json", run_description(cfg, "quality-train", created_at=utc_now(),
        policy=plan.to_dict(), training_seed=training_seed, data_split_seed=cfg["seed"],
        frozen_epoch_target=target, stop_updates=stop_updates, resume=str(resume) if resume else None,
        gradient_checkpoints=[1, 2, 10, 50, 100, 200, target["updates"]],
        learning_rate_schedule="constant existing AdamW learning rate; no tuning on official test",
        timing_is_diagnostic=True, primary_performance_evidence=False))
    sampler = runtime = None
    try:
        budget = enforce_budget(cfg)
        write_json(output / "budget.json", budget)
        key = workload_key(cfg, budget, hardware_snapshot(), probe_torch())
        write_json(output / "workload_key.json", {"sha256": key.digest, **key.to_dict()})
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(training_seed)
        model, _ = load_model(cfg)
        frozen = parameter_digest(model)
        model.to("cuda").train()
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        if any(action != "KEEP" for action in plan.actions):
            runtime = PolicyRuntime(model, optimizer, plan, cfg)
        state = {"training_seed": training_seed, "completed_updates": 0, "next_block": 0,
                 "forward_tokens": 0, "supervised_target_tokens": 0, "skipped_updates": 0,
                 "grouping_sha256": target["grouping_sha256"]}
        if resume:
            state = restore_checkpoint(resume, model, optimizer, scaler, cfg, data_manifest, frozen)
            if state["training_seed"] != training_seed or state["grouping_sha256"] != target["grouping_sha256"]:
                raise ValueError("Resume seed or update grouping differs")
            if not 0 <= state["completed_updates"] < stop_updates:
                raise ValueError("Resume checkpoint does not precede the requested endpoint")
            expected = sum(len(group) for group in groups[:state["completed_updates"]])
            if state["next_block"] != expected:
                raise ValueError("Resume cursor differs from frozen group boundary")
        else:
            save_checkpoint(output / "initial.pt", model, optimizer, scaler, cfg,
                            state.copy(), data_manifest, frozen)
        start_update = state["completed_updates"]
        initial_adapter = parameter_digest(model, True)
        points = []
        with (output / "metrics.jsonl").open("x") as stream:
            for index in range(start_update, stop_updates):
                if deadline is not None and time.monotonic() > deadline - 90:
                    save_checkpoint(output / "resume.pt", model, optimizer, scaler, cfg,
                                    state.copy(), data_manifest, frozen)
                    raise TimeoutError("Training checkpoint saved before allocation deadline")
                ids = groups[index]
                batches = [(torch.from_numpy(inputs[ids[pos:pos+cfg['train']['microbatch']]].copy()),
                            torch.from_numpy(labels[ids[pos:pos+cfg['train']['microbatch']]].copy()))
                           for pos in range(0, len(ids), cfg["train"]["microbatch"])]
                digest = {}
                selected = index+1 in (1, 2, 10, 50, 100, 200, target["updates"])
                def capture(current):
                    digest["sha256"] = gradient_digest(current)
                row = update(model, optimizer, scaler, batches, cfg, runtime=runtime,
                             audit=False, gradient_callback=capture if selected else None)
                if row["optimizer_step_skipped"] or not row["gradient_finite"]:
                    raise RuntimeError("Fixed-token trajectory encountered a skipped/nonfinite update")
                if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                    raise RuntimeError("Frozen parameter acquired a gradient")
                state["completed_updates"] = index+1
                state["next_block"] += len(ids)
                state["forward_tokens"] += row["forward_tokens"]
                state["supervised_target_tokens"] += row["target_tokens"]
                runtime_state = runtime.summary() if runtime else None
                saved = runtime_state["saved_tensors"] if runtime_state else {}
                pool = saved.get("pinned_pool", {})
                if saved.get("live_handles", 0) or pool.get("active_bytes", 0) or (runtime_state or {}).get("pending_replay_events", 0):
                    raise RuntimeError("A handle, pinned allocation or event remained live after the update")
                row.update(update=index+1, block_ids=ids, gradient_sha256=digest.get("sha256"),
                           adapter_sha256=parameter_digest(model, True) if selected else None,
                           memory=allocator_metrics(), pinned_owned_bytes=pool.get("owned_bytes", 0))
                points.append(row)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
                if runtime:
                    runtime.manager.transfer_events.clear()
                if (index+1) % 50 == 0 or index+1 == stop_updates:
                    write_json(output / "progress.json", {**state, "loss": row["loss"], "at": utc_now()})
                    print(f"seed={training_seed} update={index+1}/{stop_updates} loss={row['loss']:.6f}", flush=True)
                if (index+1) % 100 == 0 and index+1 != stop_updates:
                    save_checkpoint(output / "resume.pt", model, optimizer, scaler, cfg,
                                    state.copy(), data_manifest, frozen)
        final_adapter = parameter_digest(model, True)
        final_frozen = parameter_digest(model)
        save_checkpoint(output / "final.pt", model, optimizer, scaler, cfg, state.copy(), data_manifest, frozen)
        runtime_state = runtime.summary() if runtime else None
        memory = allocator_metrics()
        sampler.close()
        sampling = sampler.summary()
        if runtime:
            sampling["owned_pinned_pool_bytes"] = runtime.manager.pool.owned_bytes
            sampling["peak_owned_pinned_pool_bytes"] = runtime.manager.pool.peak_owned_bytes
        envelope = validate_envelope(cfg, memory, sampling)
        steps = {int(value["step"].item()) for value in optimizer.state.values() if "step" in value}
        checks = {"frozen_weights_unchanged": frozen == final_frozen,
                  "adapters_changed": initial_adapter != final_adapter,
                  "all_updates_succeeded": steps == {stop_updates}, "memory_envelope": envelope["passed"],
                  "correct_cursor": state["next_block"] == sum(len(g) for g in groups[:stop_updates]),
                  "pinned_pool_bounded": (runtime.manager.pool.peak_owned_bytes if runtime else 0) <= cfg["train"]["pinned_pool_limit_bytes"]}
        if stop_updates == len(groups):
            checks["exact_epoch_token_counts"] = all(state[k] == target[k] for k in ("forward_tokens", "supervised_target_tokens"))
            checks["all_blocks_once"] = state["next_block"] == len(inputs)
        result = {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
                  "state": state, "epoch_target": target, "start_update": start_update,
                  "adapters_after_sha256": final_adapter, "frozen_sha256": final_frozen,
                  "memory": memory, "sampling": sampling, "envelope": envelope,
                  "runtime": runtime_state, "primary_timing_evidence": False,
                  "completed_at": utc_now()}
        write_json(output / "summary.json", result)
        if not all(checks.values()):
            raise RuntimeError(f"Matched training checks failed: {checks}")
        return result
    except BaseException as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
            "error_type": type(error).__name__, "message": str(error), "at": utc_now()})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
        if runtime and not runtime.closed:
            runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--stop-updates", type=int, required=True)
    parser.add_argument("--resume")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, resolved=True)
    if args.dry_run:
        print(json.dumps(run_description(cfg, "quality-train", dry_run=True, output=args.output,
            training_seed=args.training_seed, stop_updates=args.stop_updates, plan=read_json(args.plan),
            resume=args.resume, primary_timing_evidence=False), indent=2))
        return
    configure_cache(cfg)
    run(cfg, args.plan, args.output, args.training_seed, args.stop_updates, args.resume, args.deadline)


if __name__ == "__main__":
    main()
