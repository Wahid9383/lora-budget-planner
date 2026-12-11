"""One fresh-process measurement of an extended (or original-runtime) plan."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .config import load_config
from .data import load_blocks
from .environment import hardware_snapshot
from .extended import ExtendedPlan, ExtendedRuntime
from .io import file_sha256, read_json, utc_now, write_json
from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
from .measurement import successful_updates
from .model import load_model, make_optimizer, parameter_digest, seed_everything
from .policies import Plan, PolicyRuntime
from .train import update

SOURCES = ("extended.py", "extended_run.py", "train.py", "model.py", "memory.py", "offload.py", "policies.py")


def measure(cfg, case, data_dir, output, warmup, measured):
    output = Path(output)
    output.mkdir(parents=True)
    write_json(output / "case.json", {"case": case, "config": cfg, "warmup_updates": warmup,
        "measured_updates": measured, "created_at": utc_now(),
        "source_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in SOURCES}})
    sampler = runtime = None
    try:
        inputs, labels, _ = load_blocks(data_dir, cfg)
        budget = enforce_budget(cfg)
        write_json(output / "environment.json", {"budget": budget, "hardware": hardware_snapshot(),
                                                 "torch": torch.__version__})
        sampler = ProcessSampler(budget["device_uuid"]).start()
        seed_everything(cfg["seed"])
        model, _ = load_model(cfg)
        frozen = parameter_digest(model)
        model.to("cuda").train()
        optimizer = make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["model"]["precision"] == "fp16")
        if case["runtime"] == "original":
            plan = Plan(1, "original", tuple(case["plan"]["actions"]),
                        minimum_offload_bytes=case["plan"]["minimum_offload_bytes"])
            if set(plan.actions) != {"KEEP"}:
                runtime = PolicyRuntime(model, optimizer, plan, cfg)
        else:
            runtime = ExtendedRuntime(model, ExtendedPlan(**case["plan"]), cfg)
        records, position = [], 0

        def step():
            nonlocal position
            batches, ids = [], []
            for _ in range(cfg["train"]["accumulation"]):
                index = [(position + i) % len(inputs) for i in range(cfg["train"]["microbatch"])]
                batches.append((torch.from_numpy(inputs[index].copy()), torch.from_numpy(labels[index].copy())))
                ids += index
                position += len(index)
            record = update(model, optimizer, scaler, batches, cfg, collect_metrics=False, audit=False, runtime=runtime)
            record["block_ids"] = ids
            records.append(record)

        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        before = runtime.summary() if runtime else None
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(measured):
            step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        after = runtime.summary() if runtime else None
        memory = allocator_metrics()
        sampler.close()
        sampling = sampler.summary()
        losses = [float(r["nll_sum_device"].cpu()) / r["target_tokens"] for r in records]
        norms = [float(r["grad_norm_device"].cpu()) for r in records]
        envelope = validate_envelope(cfg, memory, sampling)

        def copies(snapshot):
            if snapshot is None:
                return {}
            return snapshot["copies"] if "copies" in snapshot else snapshot["saved_tensors"]["counts"]
        first, last = copies(before), copies(after)
        checks = {"frozen_unchanged": parameter_digest(model) == frozen,
                  "all_updates_succeeded": successful_updates(optimizer) == warmup + measured,
                  "finite": all(map(math.isfinite, losses + norms)), "memory_envelope": envelope["passed"],
                  "payloads_released": (after or {}).get("live_payloads", 0) == 0}
        write_json(output / "result.json", {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
            "seconds_per_update": elapsed / measured, "timed_block_seconds": elapsed,
            "process_envelope_bytes": memory["max_reserved_bytes"] + cfg["train"]["external_allowance_bytes"],
            "memory": memory, "sampling": sampling, "envelope": envelope,
            "copies_per_update": {k: (v - first.get(k, 0)) / measured for k, v in last.items()},
            "runtime": after, "loss": losses, "gradient_norm": norms,
            "adapters_sha256": parameter_digest(model, trainable=True),
            "input_sequence_sha256": hashlib.sha256(json.dumps([r["block_ids"] for r in records]).encode()).hexdigest(),
            "completed_at": utc_now()})
    except Exception as error:
        write_json(output / "failure.json", {"status": "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
                                             "error_type": type(error).__name__, "message": str(error)[:2000]})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "case", "data", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measured", type=int, default=50)
    arguments = parser.parse_args()
    config = load_config(arguments.config, resolved=True)
    config["train"]["budget_total_bytes"] = arguments.budget
    measure(config, read_json(arguments.case), arguments.data, arguments.output, arguments.warmup, arguments.measured)
