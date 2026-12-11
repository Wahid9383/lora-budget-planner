"""Operational allocator bounds and a bounded, low-overhead host/GPU sampler."""

import os
import re
import threading
import time

from .environment import cgroup_limits

MIB = 1024**2
GIB = 1024**3


def canonical_gpu_uuid(value):
    """PyTorch may omit NVML's GPU- prefix; never guess a physical GPU index."""
    match = re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", str(value))
    if match is None:
        raise ValueError(f"Unrecognized CUDA device UUID: {value!r}")
    return "GPU-" + match.group(0).lower()


class ProcessSampler:
    def __init__(self, device_uuid, interval=0.1):
        import psutil
        import pynvml

        self.psutil, self.nvml = psutil, pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(canonical_gpu_uuid(device_uuid))
        self.process = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.records = []
        self.sample_count = 0
        self.peak_parent_rss = self.peak_worker_rss = self.peak_process_device = 0
        self.min_free_device = None
        self.other_pids = set()
        self.errors = []

    def sample(self):
        try:
            parent_rss = self.process.memory_info().rss
            worker_rss = sum(p.memory_info().rss for p in self.process.children(recursive=True)
                             if p.is_running())
            processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
            owned = [p for p in processes if p.pid == os.getpid()]
            usage = sum(p.usedGpuMemory for p in owned if p.usedGpuMemory < 2**60)
            self.other_pids.update(p.pid for p in processes if p.pid != os.getpid())
            mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
            record = {"monotonic_ns": time.monotonic_ns(), "parent_rss_bytes": parent_rss,
                      "worker_rss_sum_bytes": worker_rss, "process_device_bytes": usage if owned else None,
                      "device_free_bytes": mem.free}
            self.sample_count += 1
            self.peak_parent_rss = max(self.peak_parent_rss, parent_rss)
            self.peak_worker_rss = max(self.peak_worker_rss, worker_rss)
            self.peak_process_device = max(self.peak_process_device, usage)
            self.min_free_device = min(self.min_free_device, mem.free) if self.min_free_device is not None else mem.free
            # Bounded trace: summary peaks include all samples even after the cap.
            if len(self.records) < 2000:
                self.records.append(record)
            return record
        except Exception as error:
            if len(self.errors) < 10:
                self.errors.append(str(error))
            return None

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def start(self):
        self.sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        self.sample()
        self.nvml.nvmlShutdown()

    def summary(self):
        return {"sampling_interval_seconds": self.interval, "sample_count": self.sample_count,
                "parent_rss_peak_bytes": self.peak_parent_rss,
                "worker_rss_sum_peak_bytes": self.peak_worker_rss,
                "rss_sum_can_double_count_shared_pages": True,
                "process_device_sampled_peak_bytes": self.peak_process_device,
                "device_min_free_bytes": self.min_free_device,
                "other_compute_pids_on_assigned_gpu": sorted(self.other_pids), "sampling_errors": self.errors,
                "owned_pinned_pool_bytes": 0}


def enforce_budget(cfg):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This harness requires exactly one visible, allocated GPU")
    torch.cuda.init()
    properties = torch.cuda.get_device_properties(0)
    total, external = (cfg["train"][key] for key in ("budget_total_bytes", "external_allowance_bytes"))
    if total is None or external is None:
        raise ValueError("A measured external allowance and explicit total budget are required")
    if not 0 < external < total <= properties.total_memory:
        raise ValueError("Budget does not fit the visible GPU")
    cap = total - external
    if torch.cuda.memory.get_allocator_backend() != "native":
        raise RuntimeError("Initial budget semantics are validated only for the native allocator")
    torch.cuda.memory.set_per_process_memory_fraction(cap / properties.total_memory, 0)
    host = cgroup_limits()["effective_limit_bytes"]
    if host is None:
        import psutil
        host = psutil.virtual_memory().total
    if cfg["train"]["host_limit_bytes"] > host:
        raise ValueError("Configured host bound exceeds cgroup limit")
    return {"device_name": properties.name, "device_uuid": canonical_gpu_uuid(properties.uuid),
            "visible_total_bytes": properties.total_memory, "compute_capability": [properties.major, properties.minor],
            "allocator_backend": torch.cuda.memory.get_allocator_backend(), "allocator_cap_bytes": cap,
            "budget_total_bytes": total, "external_allowance_bytes": external,
            "effective_cgroup_limit_bytes": host, "cpu_affinity": sorted(os.sched_getaffinity(0))}


def allocator_metrics():
    import torch

    return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_reserved_bytes": torch.cuda.max_memory_reserved()}


def validate_envelope(cfg, memory, sampling):
    total = cfg["train"]["budget_total_bytes"]
    cap = total - cfg["train"]["external_allowance_bytes"]
    checks = {
        "allocated_within_cap": memory["max_allocated_bytes"] <= cap,
        "reserved_within_cap": memory["max_reserved_bytes"] <= cap,
        "reserved_plus_allowance_within_budget": memory["max_reserved_bytes"] + cfg["train"]["external_allowance_bytes"] <= total,
        "sampled_process_usage_within_budget": sampling["process_device_sampled_peak_bytes"] <= total,
        "sampled_host_rss_within_bound": sampling["parent_rss_peak_bytes"] + sampling["worker_rss_sum_peak_bytes"] <= cfg["train"]["host_limit_bytes"],
        "sampling_succeeded": sampling["sample_count"] > 0 and not sampling["sampling_errors"],
        "assigned_gpu_uncontaminated": not sampling["other_compute_pids_on_assigned_gpu"],
    }
    return {"checks": checks, "passed": all(checks.values()),
            "guarantee_scope": "Native allocator cap plus measured external allowance; sampled non-allocator usage is not a strict hardware bound."}
