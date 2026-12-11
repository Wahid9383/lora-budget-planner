"""CPU toy-chain reference for scheduling and storage-accounting tests.

This module is deliberately uncalibrated. It cannot authorize real GPU plans.
"""

import math
from dataclasses import dataclass


ACTIONS = ("KEEP", "CHECKPOINT", "OFFLOAD")


@dataclass(frozen=True)
class RegionSpec:
    name: str
    input_bytes: int
    output_bytes: int
    saved_bytes: int
    gradient_bytes: int
    forward_seconds: float
    backward_seconds: float
    replay_seconds: float
    d2h_seconds: float
    h2d_seconds: float
    forward_workspace_bytes: int = 0
    backward_workspace_bytes: int = 0
    replay_workspace_bytes: int = 0
    retain_output: bool = False
    reload_count: int = 1


@dataclass(frozen=True)
class ChainWorkload:
    regions: tuple
    persistent_bytes: int
    optimizer_state_bytes: int
    startup_peak_bytes: int
    external_allowance_bytes: int
    allocator_residual_bytes: int
    host_baseline_bytes: int
    host_limit_bytes: int
    pinned_limit_bytes: int
    embedding_seconds: float = 0.0
    head_forward_seconds: float = 0.0
    head_backward_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    head_saved_bytes: int = 0
    head_forward_workspace_bytes: int = 0
    head_backward_workspace_bytes: int = 0
    optimizer_workspace_bytes: int = 0
    reservation_granularity_bytes: int = 1
    memory_margin_bytes: int = 0
    fixture_only: bool = True

    def validate(self):
        if not self.fixture_only:
            raise ValueError("This toy model has no profile-fitted real-workload adapter")
        if not self.regions or len({r.name for r in self.regions}) != len(self.regions):
            raise ValueError("Regions must be nonempty with distinct names")
        for record in (self, *self.regions):
            for name, value in vars(record).items():
                if name.endswith("_bytes") and (type(value) is not int or value < 0):
                    raise ValueError(f"Invalid byte count {name}")
                if name.endswith("_seconds") and (not math.isfinite(value) or value < 0):
                    raise ValueError(f"Invalid duration {name}")
        if self.reservation_granularity_bytes < 1 or self.host_limit_bytes < 1:
            raise ValueError("Reservation granularity and host limit must be positive")
        for index, region in enumerate(self.regions):
            if region.input_bytes < 1 or region.output_bytes < 1 or type(region.reload_count) is not int or region.reload_count < 1:
                raise ValueError("Boundary sizes and reload counts must be positive")
            if index and self.regions[index-1].output_bytes != region.input_bytes:
                raise ValueError("Adjacent regions must share the same boundary storage size")
        return self


@dataclass(frozen=True)
class MemoryPoint:
    time_seconds: float
    update: str
    phase: str
    region: int | None
    gpu_live_bytes: int
    process_bytes: int
    pinned_owned_bytes: int
    pinned_active_bytes: int
    host_bytes: int
    storages: dict
    saved_regions: tuple


@dataclass(frozen=True)
class ScheduleEvent:
    update: str
    phase: str
    region: int | None
    start_seconds: float
    end_seconds: float
    payload_bytes: int = 0


@dataclass(frozen=True)
class SimulationResult:
    actions: tuple
    steady_update_seconds: float
    whole_run_seconds: float
    peak_process_bytes: int
    peak_gpu_live_bytes: int
    peak_pinned_owned_bytes: int
    peak_host_bytes: int
    budget_bytes: int | None
    memory_margin_bytes: int
    feasible: bool
    violations: tuple
    bottleneck: MemoryPoint
    schedule: tuple
    memory: tuple
    model_scope: str = "uncalibrated_CPU_toy_chain_only"


class _Pool:
    def __init__(self):
        self.buffers, self.free = {}, {}
        self.owned = self.active = self.next_token = 0

    def acquire(self, size):
        available = self.free.setdefault(size, [])
        if available:
            token = available.pop()
        else:
            self.next_token += 1
            token = self.next_token
            self.buffers[token] = size
            self.owned += size
        self.active += size
        return token

    def release(self, token):
        size = self.buffers[token]
        if token in self.free.setdefault(size, []):
            raise RuntimeError("Pinned toy buffer released twice")
        self.active -= size
        self.free[size].append(token)


def simulate_chain(workload, actions, budget_bytes=None):
    workload.validate()
    actions = tuple(actions)
    if len(actions) != len(workload.regions) or any(action not in ACTIONS for action in actions):
        raise ValueError("Assign exactly one supported action to every region")
    if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes <= 0):
        raise ValueError("An explicit positive GPU budget is required")
    ledger, pool, memory, schedule = {}, _Pool(), [], []
    clock, update, phase, region_id = 0.0, "startup", "startup", None

    def point():
        live = sum(size for size, owners in ledger.values())
        granularity = workload.reservation_granularity_bytes
        reserved = ((live + workload.allocator_residual_bytes + granularity - 1) // granularity) * granularity
        saved = {int(owner.split(":")[1]) for size, owners in ledger.values() for owner in owners if owner.startswith("saved:")}
        memory.append(MemoryPoint(clock, update, phase, region_id, live, reserved + workload.external_allowance_bytes,
            pool.owned, pool.active, workload.host_baseline_bytes + pool.owned,
            {name: size for name, (size, owners) in ledger.items()}, tuple(sorted(saved))))

    def allocate(name, size, owner):
        if not size:
            return
        if name in ledger:
            raise RuntimeError("Duplicate toy storage allocation")
        ledger[name] = (size, {owner})
        point()

    def retain(name, owner):
        if name in ledger:
            ledger[name][1].add(owner)
            point()

    def release(name, owner):
        if name not in ledger:
            return
        owners = ledger[name][1]
        if owner not in owners:
            raise RuntimeError("Missing toy storage owner")
        owners.remove(owner)
        if not owners:
            del ledger[name]
        point()

    def operation(label, duration, payload=0):
        nonlocal clock, phase
        phase = label
        point()
        schedule.append(ScheduleEvent(update, phase, region_id, clock, clock + duration, payload))
        clock += duration
        point()

    allocate("persistent", workload.persistent_bytes, "persistent")
    allocate("startup_temporary", max(0, workload.startup_peak_bytes-workload.persistent_bytes), "operation")
    point()
    release("startup_temporary", "operation")
    steady_duration = None
    for number in range(2):
        update = "first" if number == 0 else "steady"
        began = clock
        region_id, phase = None, "embedding"
        allocate("boundary.0", workload.regions[0].input_bytes, "forward")
        operation("embedding", workload.embedding_seconds)
        saved_gpu, payloads = {}, {}
        for index, (region, action) in enumerate(zip(workload.regions, actions)):
            region_id, phase = index, "forward"
            internal, boundary, output = f"internal.{index}", f"boundary.{index}", f"boundary.{index+1}"
            allocate(internal, region.saved_bytes, "forward")
            allocate(output, region.output_bytes, "forward")
            allocate("workspace", region.forward_workspace_bytes, "operation")
            values = [boundary] + ([internal] if region.saved_bytes else []) + ([output] if region.retain_output else [])
            if action == "KEEP":
                saved_gpu[index] = values
            elif action == "CHECKPOINT":
                saved_gpu[index] = [boundary]
            else:
                saved_gpu[index] = []
            for name in saved_gpu[index]:
                retain(name, f"saved:{index}")
            operation("forward", region.forward_seconds)
            release("workspace", "operation")
            if action == "OFFLOAD":
                payloads[index] = [(name, ledger[name][0], pool.acquire(ledger[name][0])) for name in values]
                point()
                operation("D2H", region.d2h_seconds, sum(size for name, size, token in payloads[index]))
            release(internal, "forward")
            release(boundary, "forward")
        region_id, phase = None, "head_forward"
        allocate("head_saved", workload.head_saved_bytes, "head")
        allocate("workspace", workload.head_forward_workspace_bytes, "operation")
        operation("head_forward", workload.head_forward_seconds)
        release("workspace", "operation")
        phase = "head_backward"
        allocate("workspace", workload.head_backward_workspace_bytes, "operation")
        operation("head_backward", workload.head_backward_seconds)
        release("workspace", "operation")
        release("head_saved", "head")
        release(f"boundary.{len(actions)}", "forward")
        for index in reversed(range(len(actions))):
            region, action = workload.regions[index], actions[index]
            region_id, phase = index, "backward"
            staging = []
            if action == "OFFLOAD":
                for unpack in range(region.reload_count):
                    for value, size, token in payloads[index]:
                        name = f"reload.{index}.{unpack}.{value}"
                        allocate(name, size, "backward")
                        staging.append(name)
                    operation("H2D", region.h2d_seconds, sum(size for value, size, token in payloads[index]))
            elif action == "CHECKPOINT":
                phase = "replay"
                allocate(f"recomputed.{index}", region.saved_bytes, "backward")
                allocate("workspace", region.replay_workspace_bytes, "operation")
                operation("replay", region.replay_seconds)
                release("workspace", "operation")
            phase = "backward"
            allocate(f"gradient.{index}", region.gradient_bytes, "gradient")
            allocate("workspace", region.backward_workspace_bytes, "operation")
            operation("backward", region.backward_seconds)
            release("workspace", "operation")
            release(f"recomputed.{index}", "backward")
            for name in saved_gpu[index]:
                release(name, f"saved:{index}")
            for name in staging:
                release(name, "backward")
            for value, size, token in payloads.get(index, []):
                pool.release(token)
                point()
        region_id, phase = None, "optimizer"
        if number == 0:
            allocate("optimizer_state", workload.optimizer_state_bytes, "persistent")
        allocate("workspace", workload.optimizer_workspace_bytes, "operation")
        operation("optimizer", workload.optimizer_seconds)
        release("workspace", "operation")
        phase = "zero_grad"
        for index in range(len(actions)):
            release(f"gradient.{index}", "gradient")
        point()
        if set(ledger) - {"persistent", "optimizer_state"} or pool.active:
            raise RuntimeError("A completed toy update retained graph storage or active pinned buffers")
        if number == 1:
            steady_duration = clock-began
    bottleneck = max(memory, key=lambda point: point.process_bytes)
    pinned = max(point.pinned_owned_bytes for point in memory)
    host = max(point.host_bytes for point in memory)
    violations = []
    if budget_bytes is not None and bottleneck.process_bytes + workload.memory_margin_bytes > budget_bytes:
        violations.append("gpu_budget")
    if pinned > workload.pinned_limit_bytes:
        violations.append("pinned_pool")
    if host > workload.host_limit_bytes:
        violations.append("host_memory")
    return SimulationResult(actions, steady_duration, clock, bottleneck.process_bytes,
        max(point.gpu_live_bytes for point in memory), pinned, host, budget_bytes, workload.memory_margin_bytes,
        budget_bytes is not None and not violations, tuple(violations), bottleneck, tuple(schedule), tuple(memory))


def toy_fixture_workload(regions=4):
    """Synthetic values for search verification; no number is a GPU measurement."""
    if regions not in (4, 6):
        raise ValueError("The declared fixtures have four or six regions")
    values = ((80, 1., 2., .8, .35), (140, 1.4, 2.2, 1.2, .6),
              (60, .7, 1.8, .6, .3), (100, 1.1, 2.1, .9, .45),
              (110, 1.3, 2.2, 1., .3), (70, .8, 1.9, .6, .4))
    regions = tuple(RegionSpec(f"block.{i}", 8, 8, saved, 4, forward, backward, replay, transfer, transfer,
        forward_workspace_bytes=16, backward_workspace_bytes=16, replay_workspace_bytes=12,
        retain_output=i in (1, 2)) for i, (saved, forward, backward, replay, transfer) in enumerate(values[:regions]))
    return ChainWorkload(regions, persistent_bytes=100, optimizer_state_bytes=32,
        startup_peak_bytes=180, external_allowance_bytes=16, allocator_residual_bytes=8,
        host_baseline_bytes=200, host_limit_bytes=4096, pinned_limit_bytes=4096,
        head_saved_bytes=24, head_forward_workspace_bytes=128, head_backward_workspace_bytes=64,
        head_forward_seconds=.4, head_backward_seconds=.6, optimizer_seconds=.3, optimizer_workspace_bytes=64)
