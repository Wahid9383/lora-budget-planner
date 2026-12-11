"""Bounded subprocess stages for a profile/fit/validate GPU allocation.

CUDA work stays in fresh child processes. Process-group cleanup applies only to
children started here, including their descendants, on failure or interruption.
"""

import os
import signal
import subprocess
import time
from pathlib import Path

from .config import ROOT
from .io import utc_now, write_json


class StageFailure(RuntimeError):
    def __init__(self, name, returncode):
        self.stage, self.returncode = name, returncode
        super().__init__(f"Stage {name} exited with code {returncode}; see its preserved stdout/stderr")


class StageTimeout(TimeoutError):
    pass


def set_runtime_environment():
    """Settings shared by every measured process; children inherit them."""
    for name, value in {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTORCH_ALLOC_CONF": "backend:native",
                        "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                        "OMP_NUM_THREADS": str(len(os.sched_getaffinity(0))),
                        "MKL_NUM_THREADS": str(len(os.sched_getaffinity(0)))}.items():
        os.environ.setdefault(name, value)
    source = str(ROOT / "src")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH"))))


def cpu_fit_environment(environment):
    result = dict(environment)
    result["CUDA_VISIBLE_DEVICES"] = ""
    return result


def _stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # The process-group leader can exit before its descendants. Finish cleaning
    # the group rather than using the leader's state as evidence of cleanup.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def run_stage(name, argv, root, ceiling_seconds, allocation_deadline, reserve_seconds=0, environment=None):
    root = Path(root)
    available = allocation_deadline-time.monotonic()-reserve_seconds
    ceiling = min(ceiling_seconds, available)
    if ceiling <= 0:
        raise StageTimeout(f"No time remains for {name} after the declared remaining-stage reserve")
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"stage": name, "argv": [str(value) for value in argv], "created_at": utc_now(),
        "ceiling_seconds": ceiling, "reserve_seconds": reserve_seconds,
        "status": "running", "separate_process_group": True}
    write_json(root / f"{name}.json", manifest)
    began = time.monotonic()
    with (root / f"{name}.out").open("w") as stdout, (root / f"{name}.err").open("w") as stderr:
        process = subprocess.Popen(argv, stdout=stdout, stderr=stderr, env=environment, start_new_session=True)
        try:
            returncode = process.wait(timeout=ceiling)
            if returncode:
                _stop_group(process)
                raise StageFailure(name, returncode)
        except subprocess.TimeoutExpired as error:
            _stop_group(process)
            manifest.update(status="timeout", elapsed_seconds=time.monotonic()-began)
            write_json(root / f"{name}.json", manifest)
            raise StageTimeout(f"Stage {name} exceeded its {ceiling:.1f}s ceiling") from error
        except BaseException as error:
            _stop_group(process)
            manifest.update(status="failed_or_interrupted", error_type=type(error).__name__,
                            elapsed_seconds=time.monotonic()-began)
            write_json(root / f"{name}.json", manifest)
            raise
    manifest.update(status="passed", returncode=returncode, elapsed_seconds=time.monotonic()-began)
    write_json(root / f"{name}.json", manifest)
    return manifest
