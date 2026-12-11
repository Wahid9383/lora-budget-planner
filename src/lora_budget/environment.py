"""Hardware discovery works with the standard library before installation."""

import argparse
import importlib.metadata
import inspect
import os
import platform
import resource
import socket
import sys
from pathlib import Path

from .io import command, utc_now, write_json


def cgroup_limits():
    """Read our actual cgroup and ancestors, not a guessed Slurm directory."""
    records = []
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    for line in membership:
        _, controllers, relative = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        base = Path("/sys/fs/cgroup/memory" if controllers else "/sys/fs/cgroup")
        current = base / relative.lstrip("/")
        while current == base or base in current.parents:
            values = {}
            for name in ("memory.max", "memory.current", "memory.peak", "memory.limit_in_bytes",
                         "memory.usage_in_bytes", "memory.max_usage_in_bytes"):
                target = current / name
                if target.is_file():
                    values[name] = target.read_text().strip()
            if values:
                records.append({"path": str(current), **values})
            if current == base:
                break
            current = current.parent
    numeric = []
    for record in records:
        for key in ("memory.max", "memory.limit_in_bytes"):
            value = record.get(key, "max")
            if value.isdigit() and int(value) < 2**60:
                numeric.append(int(value))
    return {"membership": membership, "ancestors": records,
            "effective_limit_bytes": min(numeric) if numeric else None}


def hardware_snapshot():
    scheduler_keys = ("SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST",
                      "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
                      "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES")
    return {
        "schema_version": 1, "created_at": utc_now(), "hostname": socket.gethostname(),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "scheduler": {key: os.environ.get(key) for key in scheduler_keys},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "memlock_rlimit": list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
        "cgroup": cgroup_limits(),
        "commands": {"gpu": command(["nvidia-smi", "-q"]),
                     "topology": command(["nvidia-smi", "topo", "-m"]),
                     "cpu": command(["lscpu"]), "memory": command(["free", "-b"]),
                     "mounts": command(["df", "-hT", ".", "/tmp"]),
                     "job": command(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]])
                     if os.environ.get("SLURM_JOB_ID") else {"status": "not_in_allocation"}},
    }


def probe_torch():
    import torch
    from torch.utils import checkpoint as cp

    capabilities = {
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "checkpoint_signature": str(inspect.signature(cp.checkpoint)),
        "non_reentrant": "use_reentrant" in inspect.signature(cp.checkpoint).parameters,
        "sac": hasattr(cp, "create_selective_checkpoint_contexts"),
        "checkpoint_policy_values": list(cp.CheckpointPolicy.__members__) if hasattr(cp, "CheckpointPolicy") else [],
        "respect_saved_tensors_hooks": "respect_saved_tensors_hooks" in inspect.signature(cp.checkpoint).parameters,
        "save_on_cpu": hasattr(torch.autograd.graph, "save_on_cpu"),
        "saved_tensors_hooks": hasattr(torch.autograd.graph, "saved_tensors_hooks"),
        "memory_snapshot": hasattr(torch.cuda.memory, "_snapshot"),
        "memory_history": hasattr(torch.cuda.memory, "_record_memory_history"),
        "packages": {},
    }
    for name in ("torch", "transformers", "peft", "datasets", "accelerate", "numpy", "psutil"):
        try:
            capabilities["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            capabilities["packages"][name] = None
    return capabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hardware-only", action="store_true")
    args = parser.parse_args()
    result = hardware_snapshot()
    if not args.hardware_only:
        result["torch"] = probe_torch()
    write_json(Path(args.output) / "hardware.json", result)
    print(f"Hardware snapshot: {args.output}/hardware.json", flush=True)


if __name__ == "__main__":
    main()
