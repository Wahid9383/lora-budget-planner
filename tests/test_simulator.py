from dataclasses import replace

import pytest

from lora_budget.simulator import simulate_chain, toy_fixture_workload as toy_workload


def test_serial_schedule_and_common_timestamp_accounting():
    workload = toy_workload()
    actions = ("KEEP", "CHECKPOINT", "OFFLOAD", "KEEP")
    result = simulate_chain(workload, actions, 2000)
    common = sum(r.forward_seconds+r.backward_seconds for r in workload.regions)
    common += workload.embedding_seconds+workload.head_forward_seconds+workload.head_backward_seconds+workload.optimizer_seconds
    added = workload.regions[1].replay_seconds + workload.regions[2].d2h_seconds+workload.regions[2].h2d_seconds
    assert result.steady_update_seconds == pytest.approx(common+added)
    assert all(b.start_seconds >= a.end_seconds for a, b in zip(result.schedule,result.schedule[1:]))
    assert all(point.gpu_live_bytes == sum(point.storages.values()) for point in result.memory)
    assert result.peak_process_bytes == max(point.process_bytes for point in result.memory)
    assert all(point.process_bytes >= point.gpu_live_bytes+workload.external_allowance_bytes for point in result.memory)
    assert result.feasible


def test_offloaded_alias_remains_resident_while_another_owner_retains_it():
    base = toy_workload()
    left = replace(base, regions=(replace(base.regions[0], retain_output=True), base.regions[1]))
    right = replace(left, regions=(replace(left.regions[0], retain_output=False), left.regions[1]))
    a = simulate_chain(left, ("KEEP", "OFFLOAD"), 2000)
    b = simulate_chain(right, ("KEEP", "OFFLOAD"), 2000)
    def after_forward(result):
        return [point for point in result.memory if point.update=="steady" and point.region==1 and point.phase=="D2H"][-1]
    assert "boundary.1" in after_forward(a).storages
    assert "boundary.1" not in after_forward(b).storages
    assert after_forward(a).gpu_live_bytes == after_forward(b).gpu_live_bytes+8


def test_repeated_reload_adds_actual_staging_and_serial_transfer_time():
    workload = toy_workload()
    a = simulate_chain(workload, ("OFFLOAD",)*4, 2000)
    other = replace(workload, regions=tuple(replace(region,reload_count=2) for region in workload.regions))
    b = simulate_chain(other, ("OFFLOAD",)*4, 2000)
    assert b.steady_update_seconds-a.steady_update_seconds == pytest.approx(sum(r.h2d_seconds for r in workload.regions))
    assert b.peak_process_bytes > a.peak_process_bytes
    assert b.peak_pinned_owned_bytes == a.peak_pinned_owned_bytes


def test_lazy_optimizer_startup_pool_and_host_bounds_are_independent():
    workload = toy_workload()
    result = simulate_chain(workload, ("OFFLOAD",)*4, 2000)
    assert not any("optimizer_state" in point.storages for point in result.memory if point.update=="first" and point.phase=="embedding")
    assert all("optimizer_state" in point.storages for point in result.memory if point.update=="steady" and point.phase=="embedding")
    final = result.memory[-1]
    assert final.pinned_active_bytes == 0 and final.pinned_owned_bytes > 0
    bounded = replace(workload, pinned_limit_bytes=1, host_limit_bytes=201)
    bad = simulate_chain(bounded, ("OFFLOAD",)*4, 2000)
    assert not bad.feasible and set(bad.violations)=={"pinned_pool","host_memory"}
    assert simulate_chain(bounded, ("KEEP",)*4, 2000).feasible
    assert not simulate_chain(workload, ("KEEP",)*4).feasible


def test_real_workloads_are_rejected_by_the_toy_model():
    with pytest.raises(ValueError, match="profile-fitted"):
        simulate_chain(replace(toy_workload(), fixture_only=False), ("KEEP",)*4, 2000)
