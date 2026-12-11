"""Workload-keyed blocking transfer calibration."""

import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import ROOT, run_description
from .io import file_sha256, fingerprint, read_json, utc_now, write_json

# Search, simulation and reporting do not execute the measured training graph.
# Adding or editing those modules must not invalidate a measurement workload.
MEASUREMENT_SOURCES = ("config.py", "costs.py", "data.py", "environment.py", "inventory.py", "measurement.py",
                       "memory.py", "model.py", "offload.py", "policies.py", "region_costs.py", "train.py")


def measurement_source_hashes(directory=None):
    directory = Path(directory) if directory is not None else ROOT / "src/lora_budget"
    return {name: file_sha256(directory / name) for name in MEASUREMENT_SOURCES}


def g03_transfer_trace_path(cfg):
    from .policies import capability_path

    capabilities=read_json(capability_path())
    evidence=capabilities.get("evidence_by_shape",{}).get(str(cfg["data"]["sequence_length"]),capabilities)
    source=Path(evidence["evidence_root"])/"offload/activation_transfer_events.json"
    return source if source.is_absolute() else ROOT/source


@dataclass(frozen=True)
class WorkloadKey:
    gpu: dict
    placement: dict
    software: dict
    model: dict
    training: dict
    runtime: dict

    def to_dict(self):
        return asdict(self)

    @property
    def digest(self):
        return fingerprint(self.to_dict())


def fit_transfer(samples):
    """Nonnegative latency + bytes / bandwidth, fitted on calibration rows only."""
    if len(samples) < 2 or len({row["bytes"] for row in samples}) < 2:
        raise ValueError("A transfer fit requires at least two distinct payload sizes")
    x = np.asarray([row["bytes"] / 2**20 for row in samples], dtype=np.float64)
    y = np.asarray([row["blocking_seconds"] for row in samples], dtype=np.float64)
    if not np.all(np.isfinite(y)) or np.any(y <= 0) or np.any(x <= 0):
        raise ValueError("Transfer sizes and durations must be positive and finite")
    matrix = np.column_stack((np.ones_like(x), x))
    unconstrained = np.linalg.lstsq(matrix, y, rcond=None)[0]
    candidates = [np.array([max(0.0, float(y.mean())), 0.0]),
                  np.array([0.0, max(0.0, float(x @ y / (x @ x)))])]
    if np.all(unconstrained >= 0):
        candidates.append(unconstrained)
    latency, per_mib = min(candidates, key=lambda pair: float(np.square(matrix @ pair - y).sum()))
    return {"kind": "nonnegative_latency_plus_bytes_over_bandwidth",
            "latency_seconds": float(latency), "seconds_per_byte": float(per_mib / 2**20),
            "effective_bytes_per_second": float(2**20 / per_mib) if per_mib > 0 else None,
            "calibration_samples": len(samples), "size_range_bytes": [int(x.min() * 2**20), int(x.max() * 2**20)]}


def predict_transfer(fit, size):
    return fit["latency_seconds"] + fit["seconds_per_byte"] * size


def residuals(fit, samples):
    if not samples:
        raise ValueError("Held-out transfer samples must be nonempty")
    absolute, relative, signed = [], [], []
    for row in samples:
        error = predict_transfer(fit, row["bytes"]) - row["blocking_seconds"]
        signed.append(error)
        absolute.append(abs(error))
        relative.append(abs(error) / row["blocking_seconds"])
    return {"samples": len(samples), "mean_absolute_seconds": statistics.mean(absolute),
            "median_absolute_relative_error": statistics.median(relative),
            "p95_absolute_relative_error": float(np.quantile(relative, 0.95)),
            "maximum_absolute_relative_error": max(relative), "mean_signed_seconds": statistics.mean(signed)}


def workload_key(cfg, budget, hardware, api):
    import torch
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(budget["device_uuid"])
        pci = pynvml.nvmlDeviceGetPciInfo(handle)
        bus = pci.busId.decode() if isinstance(pci.busId, bytes) else pci.busId
        link = {"pci_bus_id": bus,
                "pcie_max_generation": pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle),
                "pcie_max_width": pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle),
                "driver": pynvml.nvmlSystemGetDriverVersion()}
    finally:
        pynvml.nvmlShutdown()
    # lscpu includes changing clock frequencies. Only static identity/topology
    # belongs in a reusable key; the complete raw snapshot remains in the run.
    cpu_fields = {}
    for line in hardware["commands"]["cpu"].get("stdout", "").splitlines():
        if ":" in line:
            name, value = (part.strip() for part in line.split(":", 1))
            if name in ("Architecture", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)",
                        "NUMA node(s)", "Model name", "CPU family", "Model", "Stepping") or name.startswith("NUMA node"):
                cpu_fields[name] = value
    memory_nodes = next((line.split(":", 1)[1].strip() for line in Path("/proc/self/status").read_text().splitlines()
                         if line.startswith("Mems_allowed_list:")), "unknown")
    key = WorkloadKey(
        gpu={"uuid": budget["device_uuid"], "name": budget["device_name"],
             "visible_total_bytes": budget["visible_total_bytes"], **link},
        placement={"hostname": hardware["hostname"], "cpu_affinity": hardware["cpu_affinity"],
                   "topology": hardware["commands"]["topology"], "cpu": cpu_fields,
                   "allowed_memory_nodes": memory_nodes, "memory_binding": "OS default; scheduler CPU affinity and first touch"},
        software={"python": hardware["python"], "packages": api["packages"], "CUDA": api["cuda_runtime"]},
        model=cfg["model"],
        training={"sequence_length": cfg["data"]["sequence_length"], **cfg["train"],
                  "seed": cfg["seed"], "dataset": cfg["data"],
                  "optimizer": "AdamW", "foreach": False, "fused": False,
                  "adapter_dtype": "torch.float32"},
        runtime={"backend": "eager_blocking_saved_tensor_hooks", "compile": False,
                 "source_contract": "measurement_sources_v2",
                 "allocator_backend": budget["allocator_backend"],
                 "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                 "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                 "environment_lock_sha256": file_sha256(ROOT / "environment.lock.json"),
                 "source_sha256": measurement_source_hashes()})
    return key


def transfer_profile(cfg, output, shape=None, warmup=5, repetitions=30):
    """Collect the transfer costs; the full profile gate needs the policy matrix too."""
    import torch

    from .environment import hardware_snapshot, probe_torch
    from .measurement import inventory_run
    from .memory import ProcessSampler, allocator_metrics, enforce_budget, validate_envelope
    from .model import seed_everything
    from .policies import capability_path, resolve_plan

    if warmup < 1 or repetitions < 10 or repetitions % 5:
        raise ValueError("Use positive warmup and a multiple of five repetitions (at least ten)")
    expected_shape = f"seq{cfg['data']['sequence_length']}_mb{cfg['train']['microbatch']}"
    if shape is not None and shape != expected_shape:
        raise ValueError(f"Shape label must agree with the resolved configuration: {expected_shape}")
    resolve_plan(cfg, "offload")  # The correctness gate must have enabled this exact model and shape.
    source = g03_transfer_trace_path(cfg)
    observed_sizes = {row["bytes"] for row in read_json(source)}
    sizes = sorted({64 * 1024, 256 * 1024, 2**20, 4 * 2**20, 16 * 2**20, 64 * 2**20, *observed_sizes})
    if max(sizes) > cfg["train"]["pinned_pool_limit_bytes"]:
        raise ValueError("The isolated calibration buffer would exceed the owned pinned-pool bound")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "run_manifest.json", run_description(cfg, "profile", created_at=utc_now(),
        stage="transfer_pilot", shape_label=expected_shape, sizes_bytes=sizes,
        source_for_sizes_only=str(source), warmup_copies=warmup, measured_copies=repetitions,
        calibration_holdout_split="Every fifth isolated sample is held out; never fitted",
        training_updates={"warmup": 5, "measured": 10}, final_performance_evidence=False))
    sampler = None
    try:
        budget = enforce_budget(cfg)
        seed_everything(cfg["seed"])
        hardware, api = hardware_snapshot(), probe_torch()
        key = workload_key(cfg, budget, hardware, api)
        write_json(output / "workload_key.json", {"sha256": key.digest, **key.to_dict()})
        write_json(output / "environment.json", hardware)
        write_json(output / "budget.json", budget)
        write_json(output / "api_capabilities.json", api)
        write_json(output / "pipeline_status.json", {"status": "running", "stage": "isolated_transfers", "at": utc_now()})
        sampler = ProcessSampler(budget["device_uuid"]).start()
        samples, allocation_rows = [], []
        for size in sizes:
            # One reusable pinned host buffer and one GPU buffer; both directions
            # use the same blocking .copy_ call as the reference runtime.
            began = time.perf_counter()
            host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            host.fill_(173)  # Touch pages before timing copies.
            host_allocation = time.perf_counter() - began
            device = torch.empty(size, dtype=torch.uint8, device="cuda")
            device.fill_(173)
            torch.cuda.synchronize()
            allocation_rows.append({"bytes": size, "pinned_allocation_and_first_touch_seconds": host_allocation})
            for direction in ("D2H", "H2D"):
                destination, origin = (host, device) if direction == "D2H" else (device, host)
                for index in range(warmup + repetitions):
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    began = time.perf_counter()
                    destination.copy_(origin, non_blocking=False)
                    elapsed = time.perf_counter() - began
                    end.record()
                    end.synchronize()
                    if index >= warmup:
                        repeat = index - warmup
                        samples.append({"direction": direction, "bytes": size, "repeat": repeat,
                            "split": "holdout" if repeat % 5 == 4 else "calibration",
                            "blocking_seconds": elapsed, "cuda_event_region_seconds": start.elapsed_time(end) / 1000,
                            "clock": "host_wall_for_blocking_copy_call", "copy_mode": "blocking"})
                if not bool(torch.all(destination == 173)):
                    raise RuntimeError("Transfer calibration corrupted its payload")
            del host, device, destination, origin, start, end
            write_json(output / "isolated_samples.json", samples)
        sampler.close()
        isolated_sampling, isolated_memory = sampler.summary(), allocator_metrics()
        isolated_envelope = validate_envelope(cfg, isolated_memory, isolated_sampling)
        write_json(output / "isolated_resources.json", {"sampling": isolated_sampling,
            "memory": isolated_memory, "envelope": isolated_envelope,
            "maximum_live_owned_pinned_bytes": max(sizes), "allocation_samples": allocation_rows})
        if not isolated_envelope["passed"]:
            raise RuntimeError("Isolated transfer calibration exceeded its operational envelope")
        fits = {}
        for direction in ("D2H", "H2D"):
            train = [row for row in samples if row["direction"] == direction and row["split"] == "calibration"]
            held = [row for row in samples if row["direction"] == direction and row["split"] == "holdout"]
            fit = fit_transfer(train)
            fits[direction] = {"model": fit, "calibration_residuals": residuals(fit, train),
                               "heldout_residuals": residuals(fit, held)}
        write_json(output / "isolated_fits.json", fits)
        write_json(output / "pipeline_status.json", {"status": "running", "stage": "training_transfers", "at": utc_now()})
        # A new model and optimizer use the same declared key and CPU affinity.
        # Training copy costs include real contention. H2D runtime costs also
        # include GPU reload allocation; do not relabel them as isolated DMA time.
        from .shape_protocol import packed_data_path
        inventory_run(cfg, output / "training_offload", packed_data_path(cfg),
                      mode="benchmark", warmup=5, measured=10, policy="offload")
        training = read_json(output / "training_offload/inventory.json")
        events = read_json(output / "training_offload/activation_transfer_events.json")
        measured_events = [row for row in events if row["update"] > 5]
        comparisons = {direction: residuals(fits[direction]["model"],
            [row for row in measured_events if row["direction"] == direction]) for direction in fits}
        if training["diagnostics"]["runtime_policy"]["saved_tensors"]["copy_events_dropped"]:
            raise RuntimeError("Training transfer event log was truncated")
        result = {"status": "passed", "stage": "transfer_pilot", "profile_gate": "pending_full_profile_matrix",
            "workload_key_sha256": key.digest, "sizes_bytes": sizes, "isolated_fits": fits,
            "training_copy_residuals": comparisons, "training_events": len(measured_events),
            "training_run": str(output / "training_offload"), "isolated_envelope": isolated_envelope,
            "timing_contract": "Isolated host blocking copy call excludes allocation; runtime H2D includes GPU allocation.",
            "fit_status": "Residuals reported; no unvalidated accuracy threshold or simulator guarantee claimed.",
            "remaining_profile_work": ["region replay costs", "block versus attention/MLP costs",
                "single-action interactions", "mixed-policy calibration and independent prediction holdouts"],
            "async_enabled": False, "final_performance_evidence": False, "completed_at": utc_now()}
        write_json(output / "cost_table.json", result)
        write_json(output / "pipeline_status.json", {"status": "passed", "stage": "complete_transfer_pilot", "at": utc_now()})
        return {"status": result["status"], "profile_gate": result["profile_gate"], "workload_key_sha256": key.digest}
    except Exception as error:
        write_json(output / "pipeline_status.json", {"status": "failed", "error_type": type(error).__name__,
                   "message": str(error), "at": utc_now()})
        raise
    finally:
        if sampler and not sampler.stop_event.is_set():
            sampler.close()
