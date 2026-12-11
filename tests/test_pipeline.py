import os
import sys
import time

import pytest

from lora_budget.io import read_json, write_json
from lora_budget.pipeline import StageFailure, StageTimeout, cpu_fit_environment, run_stage


def test_cpu_fit_mask_does_not_leak_into_later_gpu_children():
    environment = {"CUDA_VISIBLE_DEVICES": "3", "OMP_NUM_THREADS": "8"}
    masked = cpu_fit_environment(environment)
    assert masked["CUDA_VISIBLE_DEVICES"] == ""
    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert masked["OMP_NUM_THREADS"] == "8"


def test_stage_keeps_output_and_classified_failure_without_starting_followups(tmp_path):
    first = run_stage("success", [sys.executable, "-c", "print('stage evidence')"], tmp_path, 3, time.monotonic()+10)
    assert first["status"] == "passed" and "stage evidence" in (tmp_path / "success.out").read_text()
    with pytest.raises(StageFailure) as caught:
        run_stage("bad", [sys.executable, "-c", "import sys; print('failure evidence'); sys.exit(7)"],
                  tmp_path, 3, time.monotonic()+10)
    assert caught.value.returncode == 7
    assert read_json(tmp_path / "bad.json")["status"] == "failed_or_interrupted"
    assert "failure evidence" in (tmp_path / "bad.out").read_text()


def test_stage_timeout_terminates_only_its_child_process_group(tmp_path):
    code = "import os,time; print(os.getpid(), flush=True); time.sleep(20)"
    with pytest.raises(StageTimeout):
        run_stage("slow", [sys.executable, "-c", code], tmp_path, .5, time.monotonic()+10)
    pid = int((tmp_path / "slow.out").read_text().strip())
    assert read_json(tmp_path / "slow.json")["status"] == "timeout"
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def test_reserve_prevents_launch_when_following_stages_need_the_time(tmp_path):
    with pytest.raises(StageTimeout, match="reserve"):
        run_stage("never_launched", [sys.executable, "-c", "raise RuntimeError('must not run')"],
                  tmp_path, 30, time.monotonic()+10, reserve_seconds=20)
    assert not (tmp_path / "never_launched.out").exists()
