import pytest

from lora_budget.config import ROOT, load_config
from lora_budget.workload_protocol import workload_limits, workload_scope


@pytest.mark.parametrize("length", [512, 1024, 2048])
def test_stage_ceilings_leave_headroom_and_increase_child_time_for_longer_workloads(length):
    cfg = load_config(ROOT/"configs/seq512.yaml", resolved=True)
    cfg["data"]["sequence_length"] = length
    limits = workload_limits(cfg)
    assert limits.to_dict()["maximum_stage_seconds"] < limits.allocation_seconds
    assert limits.short_process_seconds <= limits.final_process_seconds <= limits.endurance_process_seconds
    assert str(length) in workload_scope(cfg)
